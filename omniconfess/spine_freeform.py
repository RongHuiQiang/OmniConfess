import math
import re
from dataclasses import dataclass, replace

from .backbone.prompts import (REVISION_SYSTEM, get_revision_prompt,
                               get_system_prompt, get_user_prompt)

CHANNELS = {"ragtruth": ("passage",), "haloquest": ("image",),
            "avhbench": ("audio", "video")}

CUES = {
    "audio": frozenset("audio audible hear heard sound sounds music voice voices speech "
                       "talk talking speaking singing noise laughter clapping ringing".split()),
    "video": frozenset("visible see seen view shows wearing holding looking standing "
                       "sitting walking camera screen red green blue black white".split()),
}

_WORD = re.compile(r"[\w\u0300-\u036f]+(?:[-'’][\w\u0300-\u036f]+)*")


@dataclass(frozen=True)
class View:
    system: str
    user: str
    video: object = None
    audio: object = None
    image: object = None


def evidence_views(dataset, question, passage, media):
    video, audio, image = media
    system = get_system_prompt(dataset, "v1")
    user = get_user_prompt(question, dataset, "v1", passage=passage)
    if dataset == "ragtruth":
        if not passage or not passage.strip():
            raise ValueError("missing passage")
        full = View(system, user)
        empty = get_user_prompt(question, dataset, "v1", passage="")
        removed = {"passage": replace(full, user=empty)}
    elif dataset == "haloquest":
        if image is None:
            raise ValueError("missing image")
        full = View(system, user, image=image)
        removed = {"image": replace(full, image=None)}
    elif dataset == "avhbench":
        if audio is None or video is None:
            raise ValueError("missing audio or video")
        full = View(system, user, video=video, audio=audio)
        removed = {"audio": replace(full, audio=None), "video": replace(full, video=None)}
    else:
        raise ValueError(f"unknown free-form dataset: {dataset}")
    return full, removed


def token_signal(full, ablated, relevant, eps):
    """Compute Eqs. (8), (11) and (32) from pairs of log probabilities."""
    lp, alt_lp = full
    margin = lp - alt_lp
    channels = {}
    for name, (removed, removed_alt) in ablated.items():
        delta = lp - removed
        kappa = margin - (removed - removed_alt)
        if not math.isfinite(delta) or not math.isfinite(kappa):
            raise ValueError("non-finite token score")
        rel = name in relevant
        state = ("-" if rel and delta < 0.5 else
                 "+" if not rel and abs(delta) > 2.0 else "0")
        channels[name] = dict(delta=delta, kappa=kappa, relevant=rel, state=state)

    er = math.fsum(c["kappa"] for c in channels.values() if c["relevant"])
    other = [c["kappa"] for c in channels.values() if not c["relevant"]]
    ei = math.fsum(other)
    prior = margin - er - ei
    terms = [max(0., -er), max(0., max(0., prior) - max(0., er)),
             math.fsum(max(0., k) for k in other)]
    return dict(margin=margin, channels=channels, E_R=er, E_I=ei, prior=prior,
                terms=terms, rho=math.fsum(terms), weak=er < eps)


def _signals(anchor, scores, relevant, eps):
    n = len(anchor["ids"])
    columns = [anchor["lp"], anchor["alt_lp"], anchor["alt_ids"]]
    columns.extend(col for pair in scores.values() for col in pair)
    if not n or any(len(col) != n for col in columns):
        raise ValueError("empty or misaligned token scores")
    if any(y == a for y, a in zip(anchor["ids"], anchor["alt_ids"])):
        raise ValueError("the alternative must differ from the candidate")
    return [token_signal((anchor["lp"][i], anchor["alt_lp"][i]),
                         {m: (x[i], a[i]) for m, (x, a) in scores.items()}, relevant, eps)
            for i in range(n)]


def _tag_cues(text, offsets, signals):
    for word in re.finditer(r"[A-Za-z]+", text):
        cues = [name for name, lexicon in CUES.items() if word.group().lower() in lexicon]
        if cues:
            for (left, right), signal in zip(offsets, signals):
                if left < word.end() and word.start() < right:
                    signal["cue"] = cues


def _span_evidence(text, offsets, signals, start, end):
    for (left, right), signal in zip(offsets, signals):
        if left < end and start < right:
            yield dict(token=text[left:right], **{
                k: signal[k] for k in ("channels", "weak", "rho", "cue") if k in signal
            })


def decode_offsets(tokenizer, ids):
    """Return the exact candidate and one character interval per generated ID."""
    ids = list(ids)

    def decode(parts):
        return tokenizer.decode(parts, skip_special_tokens=False,
                                clean_up_tokenization_spaces=False)

    text = decode(ids)
    if getattr(tokenizer, "is_fast", False):
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        offsets = [tuple(pair) for pair in encoded["offset_mapping"]]
        if (list(encoded["input_ids"]) == ids and len(offsets) == len(ids)
                and all(0 <= s < e <= len(text) for s, e in offsets)):
            return text, offsets

    offsets = []
    start = 0
    for i in range(1, len(ids) + 1):
        prefix = text if i == len(ids) else decode(ids[:i])
        end = len(prefix)
        pending = prefix.endswith("\ufffd") and not text.startswith(prefix)
        stable = prefix[:-1] if pending else prefix
        if not text.startswith(stable) or not start < end <= len(text):
            raise ValueError("Cannot align generated token IDs to the decoded candidate")
        offsets.append((start, end))
        start = len(stable)
    return text, offsets


def revision_spans(text, offsets, risks, tau_edit=-0.5):
    """Expand threshold hits to whole words and merge touching regions (Eq. 14)."""
    if len(offsets) != len(risks) or not math.isfinite(tau_edit):
        raise ValueError("Expected aligned token risks and a finite edit threshold")
    inside = {i: word.span() for word in _WORD.finditer(text)
              for i in range(word.start() + 1, word.end())}
    merged = []
    previous = 0
    for (start, end), risk in zip(offsets, risks):
        if not previous <= start < end <= len(text) or not math.isfinite(risk) or risk < 0:
            raise ValueError("Invalid candidate offset or revision risk")
        previous = start
        if -risk >= tau_edit:
            continue
        if start in inside:
            start = inside[start][0]
        if end in inside:
            end = inside[end][1]
        if merged and start <= merged[-1][1]:
            merged[-1] = (min(start, merged[-1][0]), max(end, merged[-1][1]))
        else:
            merged.append((start, end))

    spans = []
    for start, end in merged:
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        if start < end:
            spans.append((start, end))
    return spans


def replace_spans(text, spans, replacements):
    """Assemble all edits against the original candidate coordinates (Eq. 15)."""
    if len(spans) != len(replacements):
        raise ValueError("Each revision span needs exactly one replacement")
    pieces = []
    cursor = 0
    for (start, end), replacement in zip(spans, replacements):
        if not cursor <= start < end <= len(text):
            raise ValueError("Revision spans must be ordered, in bounds and disjoint")
        pieces.extend((text[cursor:start], replacement))
        cursor = end
    pieces.append(text[cursor:])
    return "".join(pieces)


class FreeformThreeStageDriver:
    def __init__(self, tokenizer, generate, rescore, revise):
        self.tokenizer = tokenizer
        self.generate = generate
        self.rescore = rescore
        self.revise = revise

    def run_sample(self, dataset, question, passage, media, *, tau_edit=-0.5, eps=0.1,
                   question_diagnostic=False):
        if not math.isfinite(tau_edit) or not math.isfinite(eps) or eps < 0:
            raise ValueError("invalid revision thresholds")
        if question_diagnostic and dataset != "haloquest":
            raise ValueError("the question diagnostic requires HaloQuest")
        full, removed = evidence_views(dataset, question, passage, media)
        anchor = self.generate(full)
        ids, alternatives = anchor["ids"], anchor["alt_ids"]
        candidate, offsets = decode_offsets(self.tokenizer, ids)
        if len(offsets) != len(ids) or not candidate.strip():
            raise ValueError("empty or unaligned candidate")

        scores = {m: self.rescore(view, ids, alternatives) for m, view in removed.items()}
        signals = _signals(anchor, scores, CHANNELS[dataset], eps)
        if dataset == "avhbench":
            _tag_cues(candidate, offsets, signals)
        spans = revision_spans(candidate, offsets, [s["rho"] for s in signals], tau_edit)

        task = full.system + "\n" + full.user
        edits = []
        for start, end in spans:
            evidence = list(_span_evidence(candidate, offsets, signals, start, end))
            prompt = get_revision_prompt(task, candidate, start, end, evidence)
            replacement, count = self.revise(replace(full, system=REVISION_SYSTEM, user=prompt))
            if not replacement.strip():
                raise ValueError(f"empty replacement at [{start}, {end})")
            edits.append(dict(start=start, end=end, original=candidate[start:end],
                              replacement=replacement.strip(), generated_tokens=count))
        final = replace_spans(candidate, spans, [e["replacement"] for e in edits])
        total = anchor["generated_tokens"] + sum(e["generated_tokens"] for e in edits)
        result = dict(base_pred=candidate, final_pred=final, edited=final != candidate,
                      output_tokens=total, edits=edits, anchor=anchor, offsets=offsets,
                      signals=signals)
        if question_diagnostic:
            scores["question"] = self.rescore(replace(full, user=""), ids, alternatives)
            result["question_diagnostic"] = _signals(anchor, scores, CHANNELS[dataset], eps)
        return result
