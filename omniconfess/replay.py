import csv
import json
import random
from collections import Counter
from pathlib import Path

from .judgment import (CHANNELS, GRID, PROTOCOL, TAU, decide, relevant_channel,
                       prompts, validate_prediction)

ROOT = Path(__file__).resolve().parents[1]
SIZES = {"phd": (608, 298), "cmm": (301, 420), "pubmedqa": (409, 59)}
FACET = {"overrely_audio_ignore_visual": "video", "overrely_visual_ignore_audio": "audio"}


def benchmark(ds, pubmed_labels=None):
    path = ROOT / "OmniHalluBench" / ds / "annotations" / (ds + ".json")
    items = json.loads(path.read_text(encoding="utf-8"))
    examples = {r["uid"]: r for r in items}
    if len(examples) != len(items):
        raise ValueError("duplicate benchmark UID")
    truth = {uid: r["label"] for uid, r in examples.items()}
    if ds == "pubmedqa":
        if not pubmed_labels:
            raise ValueError("provide --pubmed_labels with the eight UID decisions")
        mapping = json.loads(Path(pubmed_labels).read_text(encoding="utf-8"))
        if set(mapping) != {u for u, label in truth.items() if label == "maybe"}:
            raise ValueError("map exactly the eight Maybe UIDs and no others")
        truth.update(mapping)
    pos, neg = SIZES[ds]
    if Counter(truth.values()) != {"yes": pos, "no": neg}:
        raise ValueError(f"{ds}: wrong labels or distribution for this protocol")
    return examples, truth


def load_rows(path, ds, arm="gamma", pubmed_labels=None):
    examples, truth = benchmark(ds, pubmed_labels)
    results = {}
    config = None
    with open(path, encoding="utf-8") as stream:
        for i, line in enumerate(stream, 1):
            row = json.loads(line)
            uid = row["uid"]
            if uid not in examples or uid in results or row["dataset"] != ds:
                raise ValueError(f"{path}:{i}: unknown, wrong-dataset or duplicate UID {uid}")
            validate_prediction(row)
            run = row["run"]
            if config is None:
                config = run
            if run != config or run["arm"] != arm:
                raise ValueError(f"{uid}: mixed or wrong run")
            raw = examples[uid]
            system, user = prompts(ds, raw, run)
            if (row["question"] != raw["question"] or row["raw_label"] != raw["label"]
                    or row["media"] != raw.get("media") or row["system_prompt"] != system
                    or row["user_prompt"] != user):
                raise ValueError(f"{uid}: annotation, media or prompt differs from this run")
            row["gt"] = truth[uid]
            results[uid] = row
    if results.keys() != examples.keys():
        raise ValueError(f"{ds}: expected {len(examples)} distinct UIDs, got {len(results)}")
    return results


def metrics(rows, predictions):
    if not rows or rows.keys() != predictions.keys():
        raise ValueError("score exactly the same nonempty UID set")
    return binary_metrics((r["gt"], predictions[u]) for u, r in rows.items())


def binary_metrics(pairs):
    counts = Counter(pairs)
    tp, fp = counts["yes", "yes"], counts["no", "yes"]
    tn, fn = counts["no", "no"], counts["yes", "no"]
    if tp + fp + tn + fn != sum(counts.values()):
        raise ValueError("non-binary input")
    den_f1 = 2 * tp + fp + fn
    den_idx = (tn + fp) * tp + (tp + fn) * tn
    return {"n": sum(counts.values()), "TP": tp, "FP": fp, "TN": tn, "FN": fn,
            "Yes-F1": 200 * tp / den_f1 if den_f1 else 0.0,
            "Idx": 200 * tp * tn / den_idx if den_idx else 0.0}


def replay_prediction(row, tau, channel=None):
    cf = row["cf"]
    channel = channel or cf["channel"]
    return decide(cf["full"], cf["ablated"][channel], tau)["final"]


def compare_cmm(rows, reference=None):
    """Form all arms from one recorded method run. v0 is a separate prompt test."""
    examples, _ = benchmark("cmm")
    if rows.keys() != examples.keys():
        raise ValueError("expected the complete CMM evaluation")
    run = next(iter(rows.values()))["run"]
    if run["arm"] != "gamma":
        raise ValueError("expected the method run")
    arms = {}
    if reference is not None:
        if reference.keys() != rows.keys():
            raise ValueError("v0 and method must cover identical UIDs")
        other = next(iter(reference.values()))["run"]
        if run.get("audio_rate") != other.get("audio_rate"):
            raise ValueError("CMM reference and method have different audio rate metadata")
        if (other["arm"] != "reference" or
                any(run[k] != other[k] for k in ("model", "seed", "max_new_tokens",
                                                "frames", "frame_size", "protocol"))):
            raise ValueError("reference and method must match except for prompt and correction")
        arms["reference_v0"] = {u: r["pred"] for u, r in reference.items()}
    arms.update({name: {} for name in ("matched_no_correction", "automatic",
                                        "swapped", "annotated", "random")})
    rng = random.Random(run["seed"])
    for u in sorted(rows):
        r = rows[u]
        arms["matched_no_correction"][u] = r["cf"]["candidate"]
        query = relevant_channel("cmm", r["question"])
        label_channel = FACET[examples[u]["facets"]["hallucination_type"]]
        for name, ch in (("automatic", query),
                         ("swapped", "audio" if query == "video" else "video"),
                         ("annotated", label_channel),
                         ("random", rng.choice(CHANNELS["cmm"]))):
            arms[name][u] = replay_prediction(r, run["tau"], ch)
        if arms["automatic"][u] != r["pred"]:
            raise ValueError(f"{u}: automatic replay disagrees with inference")
    return {name: metrics(rows, preds) for name, preds in arms.items()}


def run_grid(args):
    """Replay the fixed five-point sweep. Compute means before any display rounding."""
    datasets = [args.dataset] if args.dataset else list(CHANNELS)
    if args.dry_run:
        print("Binary gamma grid", GRID, "default", TAU)
        return
    if args.input and not args.dataset:
        raise ValueError("--input requires --dataset")
    if args.cmm_reference and "cmm" not in datasets:
        raise ValueError("--cmm_reference requires a CMM method run")
    directory = Path(args.input_dir) if args.input_dir else Path(args.repo_root) / "outputs"
    reports, sweeps, configs = [], {}, []
    for ds in datasets:
        if args.input:
            path = Path(args.input)
        else:
            matches = list(directory.rglob(f"{ds}_confess_{PROTOCOL}_gamma.jsonl"))
            if len(matches) != 1:
                raise ValueError(f"{ds}: expected one full method run in {directory}, got {len(matches)}")
            path = matches[0]
        rows = load_rows(path, ds, pubmed_labels=args.pubmed_labels)
        run = next(iter(rows.values()))["run"]
        # Audio rate applies to CMM only. Its two arms are checked in compare_cmm.
        configs.append({k: v for k, v in run.items() if k != "audio_rate"})
        sweeps[ds] = {}
        for tau in GRID:
            result = metrics(rows, {u: replay_prediction(r, tau) for u, r in rows.items()})
            sweeps[ds][tau] = result
            reports.append(dict(dataset=ds, condition="gamma", tau=tau, **result))
        if ds == "cmm":
            ref = load_rows(args.cmm_reference, ds, "reference") if args.cmm_reference else None
            for arm, result in compare_cmm(rows, ref).items():
                tau = "" if arm in {"reference_v0", "matched_no_correction"} else run["tau"]
                reports.append(dict(dataset=ds, condition=arm, tau=tau, **result))
        else:
            result = metrics(rows, {u: r["cf"]["candidate"] for u, r in rows.items()})
            reports.append(dict(dataset=ds, condition="matched_no_correction", tau="", **result))
    if len(sweeps) == len(CHANNELS):
        if any(c != configs[0] for c in configs):
            raise ValueError("use a consistent backbone and generation configuration for the mean")
        for tau in GRID:
            reports.append({"dataset": "judgment_mean", "condition": "gamma", "tau": tau,
                            **{k: sum(s[tau][k] for s in sweeps.values()) / len(sweeps)
                               for k in ("Yes-F1", "Idx")}})
        matched = [r for r in reports if r["condition"] == "matched_no_correction"]
        reports.append({"dataset": "judgment_mean", "condition": "matched_no_correction", "tau": "",
                        **{k: sum(r[k] for r in matched) / len(matched) for k in ("Yes-F1", "Idx")}})
    with open(args.out, "x", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(reports[0]))
        writer.writeheader()
        writer.writerows(reports)
    for r in reports:
        print(r["dataset"], r["condition"], r["tau"], f'F1={r["Yes-F1"]:.2f} Idx={r["Idx"]:.2f}')
