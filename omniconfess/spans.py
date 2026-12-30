import math
import re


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

_WORD = re.compile(r"[\w\u0300-\u036f]+(?:[-'’][\w\u0300-\u036f]+)*")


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
