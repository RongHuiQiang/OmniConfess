import hashlib
import json
import os
import time
from pathlib import Path

import torch

from .judgment import (PROTOCOL, decide, decision_slot, initial,
                       prompts, relevant_channel, validate_prediction)
from .backbone import (
    load_dataset, load_media_for_item, resolve_media_path, load_model, build_inputs,
    prepare_for_thinker, build_user_content_with_media_tokens, make_messages,
    make_result, save_result,
)
from .common import set_seed, token_logprobs, attach_record, write_time
from .spine import (ThreeStageConfessProcessor, teacher_force_lp, greedy_anchor,
                    teacher_force_pairs, greedy_replacement)
from .spine_freeform import CHANNELS as FREEFORM_CHANNELS, FreeformThreeStageDriver

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def _build_view(processor, model, system_prompt, pv, av, iv, user_prompt, ds='phd'):
    uc = build_user_content_with_media_tokens(pv, av, iv, user_prompt)
    return prepare_for_thinker(
        build_inputs(processor, model, make_messages(system_prompt, uc),
                     pv, av, iv, ds), model)


class BinaryGammaProcessor(ThreeStageConfessProcessor):
    def __init__(self, model, tokenizer, prompt_len, dataset, channel, views, tau):
        super().__init__(tokenizer, prompt_len)
        self.model, self.dataset = model, dataset
        self.channel, self.views, self.tau = channel, views, tau

    def _at_decision(self, gen, am):
        tail = self.tokenizer.decode(gen[-12:])
        token = self.tokenizer.decode([am])
        if not decision_slot(tail, token, self.dataset):
            return False
        lead = token[:len(token) - len(token.lstrip())]
        words = ("yes", "no") if token.strip().islower() else ("Yes", "No")
        if token.strip().isupper():
            words = ("YES", "NO")
        ids = [self.tokenizer.encode(lead + w, add_special_tokens=False) for w in words]
        if not all(len(x) == 1 for x in ids) or ids[0] == ids[1]:
            raise ValueError("Yes and No must be distinct single tokens")
        self.class_ids = (ids[0][0], ids[1][0])
        if token.strip().lower() != "maybe" and am not in self.class_ids:
            raise ValueError("greedy class token does not match the tokenizer")
        self.prefix = list(gen)
        return True

    def confess(self, prefix_ids):
        return {name: teacher_force_lp(self.model, view, prefix_ids, self.class_ids)
                for name, view in self.views.items()}

    def decide(self, full_view, ablated):
        full = [full_view["ly_full"], full_view["ln_full"]]
        if self.views:
            result = decide(full, ablated[self.channel], self.tau)
        else:
            result = dict(candidate=initial(full), final=initial(full), intervened=0)
        forced = self.class_ids[int(result["final"] == "no")]
        result.update(dec_index=len(self.prefix), prefix_ids=self.prefix,
                      greedy_token=full_view["am"], forced_token=forced,
                      class_ids=list(self.class_ids), channel=self.channel,
                      full=full, ablated=ablated)
        return forced, result


def _binary_views(args, item, processor, model, media):
    ds = args.datasets
    video, audio, image = media
    channel = relevant_channel(ds, item["question"])
    system, user = prompts(ds, item, {"prompt": args.prompt_version, "arm": args.decision})

    def view(v=video, a=audio, i=image, text=user):
        return _build_view(processor, model, system, v, a, i, text, ds)

    if ds == "phd":
        if image is None:
            raise ValueError("missing image")
        views = {"image": view(i=None)}
    elif ds == "cmm":
        if video is None or audio is None:
            raise ValueError("missing audio or video")
        views = {} if args.decision == "reference" else {
            "audio": view(a=None), "video": view(v=None)}
    else:
        stripped = _strip_passage_line(user)
        if stripped == user or not item.get("passage"):
            raise ValueError("missing Passage line")
        views = {"passage_line": view(text=stripped)}
    return view(), views, channel, system, user


def run_binary(args):
    from .backbone.model import MODEL_PATH
    ds = args.datasets
    config = dict(protocol=PROTOCOL, arm=args.decision, prompt=args.prompt_version,
                  model=MODEL_PATH, seed=args.seed, max_new_tokens=args.max_new_tokens,
                  tau=args.tau if args.decision == "gamma" else None,
                  frames=int(os.getenv("OMNI_NUM_FRAMES", "8")),
                  frame_size=int(os.getenv("OMNI_FRAME_SIZE", "224")))
    set_seed(args.seed)
    data = load_dataset(args.data_path, args.data_root)
    if args.dry_run:
        data = data[:3]
    by_uid = {r["uid"]: r for r in data}
    if not data or len(data) != len(by_uid) or not all(by_uid):
        raise ValueError("one unique UID is required per example")
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.time_path, exist_ok=True)
    stem = args.file_name + "_" + PROTOCOL + "_" + args.decision
    if args.dry_run:
        stem += "_smoke"
    path = os.path.join(args.output_dir, stem + ".jsonl")
    if ds == "cmm":
        # The resume check must see the same audio rate as the loader.
        processor, model = load_model()
        rate = getattr(getattr(processor, "feature_extractor", None), "sampling_rate", None)
        if type(rate) is not int or rate <= 0:
            raise ValueError("CMM requires a positive integer audio sampling rate")
        config["audio_rate"] = rate
    done = set()
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as saved:
            for line in saved:
                row = json.loads(line)
                validate_prediction(row)
                uid = row["uid"]
                if (uid in done or uid not in by_uid or row["run"] != config or
                        row["dataset"] != ds or row["question"] != by_uid[uid]["question"] or
                        row["media"] != by_uid[uid]["_raw"].get("media") or
                        row["raw_label"] != by_uid[uid]["label"] or
                        (row["system_prompt"], row["user_prompt"]) != prompts(ds, by_uid[uid], config)):
                    raise ValueError("incompatible resume data; use a new output path")
                done.add(uid)
    if len(done) == len(data):
        print("[done]", path)
        return

    if ds != "cmm":
        processor, model = load_model()
    tokenizer = processor.tokenizer
    start, tokens = time.time(), 0
    for uid, item in by_uid.items():
        if uid in done:
            continue
        t0 = time.time()
        media = load_media_for_item(item, args.data_path, args.data_root,
                                    audio_sr=config.get("audio_rate"))
        clean, views, channel, system, user = _binary_views(args, item, processor, model, media)
        length = clean["input_ids"].shape[1]
        hook = BinaryGammaProcessor(model, tokenizer, length, ds, channel, views, args.tau)
        with torch.inference_mode():
            out = model.thinker.generate(
                **clean, max_new_tokens=args.max_new_tokens, do_sample=False,
                num_beams=1, pad_token_id=tokenizer.eos_token_id,
                output_scores=args.record_process, return_dict_in_generate=True,
                logits_processor=[hook])
        generated = out.sequences[0][length:].cpu()
        cf = hook.record
        if (cf is None or generated.tolist()[:cf["dec_index"]] != cf["prefix_ids"]
                or generated.tolist()[cf["dec_index"]] != cf["forced_token"]):
            raise ValueError(f"{uid}: missing or inconsistent decision token")
        response = tokenizer.decode(generated, skip_special_tokens=True).strip()
        row = make_result(item, response, ds, PROTOCOL + "/" + args.decision,
                          time_sec=time.time() - t0)
        row.update(uid=uid, raw_label=item["label"], pred=cf["final"], cf=cf,
                   run=config, status="success", system_prompt=system, user_prompt=user,
                   media=item["_raw"].get("media"))
        if args.record_process:
            attach_record(row, cf, generated, token_logprobs(generated, out.scores), length, True)
        validate_prediction(row)
        save_result(row, path)
        tokens += len(generated)
        del clean, views, hook, out
    write_time(args.time_path, stem, start, tokens)
    print("[done]", path)


def _strip_passage_line(user_prompt):
    lines = user_prompt.split('\n')
    if lines and lines[0].startswith('Passage:'):
        return '\n'.join(lines[1:])
    return user_prompt


def _freeform_driver(args):
    processor, model = load_model()
    tokenizer = processor.tokenizer

    def prepare(view):
        return _build_view(processor, model, view.system, view.video,
                           view.audio, view.image, view.user, args.datasets)

    def generate(view):
        return greedy_anchor(model, tokenizer, prepare(view), args.max_new_tokens)

    def rescore(view, ids, alt_ids):
        return teacher_force_pairs(model, prepare(view), ids, alt_ids)

    def revise(view):
        return greedy_replacement(model, tokenizer, prepare(view), args.revision_tokens)

    rate = None
    if args.datasets == "avhbench":
        extractor = getattr(processor, "feature_extractor", None)
        rate = getattr(extractor, "sampling_rate", None)
        if not rate:
            raise ValueError("expected an audio frontend with a sampling rate")
    return FreeformThreeStageDriver(tokenizer, generate, rescore, revise), rate


def _synchronize():
    if torch.cuda.is_available():
        for device in range(torch.cuda.device_count()):
            torch.cuda.synchronize(device)


def run_freeform(args):
    from .backbone.model import MODEL_PATH

    set_seed(args.seed)
    items = load_dataset(args.data_path, args.data_root)
    if not items or len({item["uid"] for item in items}) != len(items):
        raise ValueError("expected one unique UID per example")
    if any(not item["uid"] or item["_raw"]["dataset"] != args.datasets for item in items):
        raise ValueError("missing UID or mismatched dataset")

    shard = items[args.shard::args.nshards]
    stem = args.file_name + "_freeform_v1"
    if args.nshards > 1:
        stem += f"_s{args.shard}of{args.nshards}"
    if args.dry_run:
        shard = shard[:3]
        stem += "_smoke"
    if args.question_diagnostic:
        stem += "_question_diagnostic"
    if not shard:
        raise ValueError("empty shard")

    missing = set()
    if args.datasets == "haloquest":
        folder = os.path.dirname(args.data_path)
        for item in items:
            path = resolve_media_path(item.get("image_path"), folder, args.data_root)
            if not path or not os.path.isfile(path):
                missing.add(item["uid"])
        if len(missing) == len(items):
            raise FileNotFoundError("No HaloQuest images found; check --data_root")
        for item in shard:
            if item["uid"] in missing:
                print(f"[skip] {item['uid']}: missing image {item.get('image_path')}", flush=True)
        shard = [item for item in shard if item["uid"] not in missing]

    output = Path(args.output_dir) / (stem + ".jsonl")
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(".partial")
    source = json.dumps([MODEL_PATH, str(Path(args.data_root).resolve())]).encode()
    config = dict(protocol="freeform-v1", model=Path(MODEL_PATH).name, prompt=args.prompt_version,
                  source=hashlib.sha256(source).hexdigest(),
                  seed=args.seed, max_new_tokens=args.max_new_tokens,
                  revision_tokens=args.revision_tokens, tau_edit=args.tau_edit, eps=args.eps,
                  question_diagnostic=args.question_diagnostic, shard=args.shard,
                  nshards=args.nshards, dry_run=args.dry_run,
                  frames=int(os.getenv("OMNI_NUM_FRAMES", "8")),
                  frame_size=int(os.getenv("OMNI_FRAME_SIZE", "224")),
                  annotations=hashlib.sha256(Path(args.data_path).read_bytes()).hexdigest())
    if missing:
        config["missing_image_uids"] = sorted(missing)

    done = 0
    audio_rate = None
    if output.exists() and partial.exists():
        raise ValueError(f"conflicting completed and partial outputs for {stem}")
    saved = output if output.exists() else partial
    if saved.exists():
        with saved.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.endswith("\n"):
                    raise ValueError(f"unsealed row in {saved}")
                row = json.loads(line)
                if done == 0:
                    audio_rate = row["audio_rate"]
                if (done >= len(shard) or row["audio_rate"] != audio_rate
                        or row["uid"] != shard[done]["uid"]
                        or row["run"] != config or row["status"] != "success"
                        or not row["final_pred"].strip()):
                    raise ValueError(f"incompatible resume file: {saved}")
                done += 1
    if output.exists():
        if done != len(shard):
            raise ValueError(f"incomplete output file: {output}")
        print(f"[done] {done} samples in {output}")
        return

    if not shard:
        print("[done] no available images in this shard")
        return
    if done < len(shard):
        driver, rate = _freeform_driver(args)
        if done and audio_rate != rate:
            raise ValueError(f"audio sampling rate changed for {saved}")
        with partial.open("a", encoding="utf-8") as stream:
            for item in shard[done:]:
                uid = item["uid"]
                try:
                    _synchronize()
                    start = time.perf_counter()
                    media = load_media_for_item(item, args.data_path, args.data_root,
                                                audio_sr=rate)
                    record = driver.run_sample(
                        args.datasets, item["question"], item["passage"], media,
                        tau_edit=args.tau_edit, eps=args.eps,
                        question_diagnostic=args.question_diagnostic)
                    _synchronize()
                    elapsed = time.perf_counter() - start
                except Exception as exc:
                    raise RuntimeError(f"{args.datasets}/{uid}: {exc}") from exc
                record.update(uid=uid, id=item["id"], question=item["question"], gt=item["gt"],
                              dataset=args.datasets, method=config["protocol"], run=config,
                              audio_rate=rate, time_sec=elapsed, status="success",
                              pred=record["final_pred"])
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                stream.flush()
    partial.replace(output)
    print(f"[done] {len(shard)} samples in {output}")


def dispatch(args):
    ds = args.datasets
    if ds in FREEFORM_CHANNELS:
        return run_freeform(args)
    return run_binary(args)


def main():
    from .cli import parse_args
    return dispatch(parse_args())


if __name__ == "__main__":
    main()
