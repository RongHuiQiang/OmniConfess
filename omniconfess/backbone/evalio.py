# -*- coding: utf-8 -*-
import re
import json
import os

BINARY_DATASETS = {"cmm", "phd", "pope", "pubmedqa"}


def read_records(file_path):
    """Read a JSON array or JSONL without silently dropping malformed rows."""
    with open(file_path, encoding="utf-8-sig") as stream:
        text = stream.read()
    if text.lstrip().startswith("["):
        data = json.loads(text)
    else:
        data = []
        for i, line in enumerate(text.splitlines(), 1):
            if line.strip():
                try:
                    data.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{file_path} line {i}: {exc.msg}") from exc
    if not data or not all(isinstance(row, dict) for row in data):
        raise ValueError("Expected nonempty JSONL records or a JSON array of objects")
    return data


def parse_judgment(text):
    text = str(text).strip().lower()
    if r'\boxed' in text:
        boxes = re.findall(r'\\boxed\s*\{(?:\{([^{}]*)\}|([^{}]*))\}', text)
        answer = ''.join(boxes[0]).strip(' .!') if len(boxes) == 1 else ''
    else:
        text = re.split(r'\b(?:judgment|(?:final\s+)?answer)\s*:\s*', text)[-1]
        match = re.match(r'[\[({"\s]*(yes|no|maybe)\b', text)
        if not match:
            match = re.search(r'\b(yes|no|maybe)[\])}".!\s]*$', text)
        answer = match[1] if match and not re.search(
            r'\b(?:yes|no|maybe)\s*(?:/|\bor\b)\s*(?:yes|no|maybe)\b', text) else ''
    return answer if answer in ('yes', 'no', 'maybe') else None


_BAD_TEMPLATES = [
    "please think step by step, and then provide your final answer.",
    "please provide the final answer:",
    "answer:[your answer here]",
    "[your answer here]",
    "the reasoning steps are:",
    "please generate the next logical reasoning step.",
]


def _is_bad_template(text):
    t = text.lower().strip()
    return any(t == b or t.startswith(b) for b in _BAD_TEMPLATES)


def _strip_brackets(text):
    m = re.fullmatch(r'\[([^\]]{1,200})\]', text.strip())
    if m:
        inner = m.group(1).strip()
        if 'your answer' not in inner.lower():
            return '' if _is_bad_template(inner) else inner
    return text


def _parse_text_answer(text, dataset_name):
    if not text or not str(text).strip():
        return ''
    text_clean = str(text).strip()

    m = list(re.finditer(r'(?:Final Answer|final answer):\s*(.+)', text_clean, re.DOTALL))
    if m:
        ans = m[-1].group(1).strip().split('\n')[0].strip()
        if ans and not _is_bad_template(ans):
            return _strip_brackets(ans)

    m = list(re.finditer(r'Answer:\s*(.+)', text_clean, re.DOTALL | re.IGNORECASE))
    if m:
        ans = m[-1].group(1).strip().split('\n')[0].strip()
        if ans and not _is_bad_template(ans):
            return _strip_brackets(ans)

    m = re.search(r'[Tt]he answer is[:\s]+(.+)', text_clean)
    if m:
        ans = m.group(1).split('\n')[0].strip().rstrip('.')
        if ans and not _is_bad_template(ans):
            return _strip_brackets(ans)

    if _is_bad_template(text_clean):
        return ''

    if len(text_clean) > 500:
        paragraphs = [p.strip() for p in text_clean.split('\n\n') if p.strip()]
        if paragraphs and paragraphs[-1] != text_clean:
            return _parse_text_answer(paragraphs[-1], dataset_name)

    return _strip_brackets(text_clean)


def parse_pred(raw_output, dataset_name):
    ds = dataset_name.lower()
    for key in BINARY_DATASETS:
        if key in ds:
            return parse_judgment(raw_output)
    return _parse_text_answer(raw_output, dataset_name)


def save_result(result_dict, output_path):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'a', encoding='utf-8') as f:
        f.write(json.dumps(result_dict, ensure_ascii=False) + '\n')
        f.flush()


def make_result(
    item,
    raw_output,
    dataset_name,
    method_name,
    time_sec=None,
    cot=None,
):
    pred = parse_pred(raw_output, dataset_name)
    result = {
        "id":          item.get('id', ''),
        "question":    item.get('question', ''),
        "gt":          item.get('gt', ''),
        "pred":        pred,
        "group_key":   item.get('group_key', 'Default'),
        "sub_category": item.get('group_key', 'Default'),
        "dataset":     dataset_name,
        "method":      method_name,
    }
    if raw_output is not None:
        result["raw_output"] = raw_output
    if cot is not None:
        result["cot"] = cot
    if time_sec is not None:
        result["time_sec"] = round(time_sec, 3)
    return result
