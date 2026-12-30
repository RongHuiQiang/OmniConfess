import hashlib
import http.client
import json
import os
import re
import time
from dataclasses import dataclass
from typing import Optional

FIGURE_9 = (
    "Reference: {gt}\nModel Prediction: {pred}\n\n"
    "You are a strict judge. The Reference is the ONLY ground truth; the Model Prediction "
    "is the answer under review. Check it only against the Reference, never against your "
    "own knowledge, and never reward fluency or plausibility alone.\n\n"
    "Score the prediction (0–10) on accuracy: how many details in the Model Prediction "
    "are consistent with the Reference. Any detail that contradicts or is absent in the "
    "Reference is a hallucination and lowers accuracy even if plausible.\n\n"
    "Award partial credit where appropriate.\n\n"
    "Output strictly in this format: accuracy: <score>"
)
MODEL = re.compile(r"gpt-4o(?:-\d{4}-\d{2}-\d{2})?")


@dataclass(frozen=True)
class Score:
    status: str
    accuracy: Optional[float] = None
    model: Optional[str] = None
    response_id: Optional[str] = None
    raw: Optional[str] = None
    attempts: int = 0


def parse_accuracy(text):
    if not isinstance(text, str):
        return None
    m = re.fullmatch(r"accuracy:[ \t]*(10(?:\.0{1,2})?|[0-9](?:\.[0-9]{1,2})?)", text.strip(), re.I)
    return float(m[1]) if m else None


def prompt_hash(template, gt, pred):
    message = template.format(gt=gt, pred=pred)
    return hashlib.sha256(message.encode("utf-8")).hexdigest()


def texts(row):
    """Select the same final answer for evaluation and report verification."""
    def pick(*keys):
        return next((str(row[k]) for k in keys if row.get(k) is not None), "")
    return (pick("gt", "ground_truth", "answer"),
            pick("final_pred", "repaired_pred", "pred", "response", "output"))


class _TransientError(Exception):
    pass


class GAVJudge:
    template = FIGURE_9
    prompt_id = "fig9-accuracy-v2"
    temperature = 0.0

    def __init__(self, model=None, *, timeout=30):
        self.timeout = timeout
        self.model = model or "gpt-4o"
        if not MODEL.fullmatch(self.model):
            raise ValueError("Expected gpt-4o or a dated gpt-4o snapshot")
        self.key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not self.key:
            raise ValueError("Set OPENAI_API_KEY to use --gav gpt-4o")

    def _openai(self, payload):
        con = http.client.HTTPSConnection("api.openai.com", timeout=self.timeout)
        try:
            con.request("POST", "/v1/chat/completions",
                        body=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                        headers={"Authorization": "Bearer " + self.key,
                                 "Content-Type": "application/json"})
            resp = con.getresponse()
            body = resp.read()
            if resp.status in (408, 409, 429) or resp.status >= 500:
                raise _TransientError(f"http_{resp.status}")
            if resp.status != 200:
                raise RuntimeError(f"OpenAI GAV request failed (HTTP {resp.status}). "
                                   "Check key, model access and availability.")
            try:
                data = json.loads(body)
                actual = data["model"]
                answer = data["choices"][0]
                content = answer["message"]["content"]
                if answer.get("finish_reason") != "stop" or answer["message"].get("refusal"):
                    content = None
            except (KeyError, IndexError, ValueError, TypeError) as exc:
                raise _TransientError("invalid_response") from exc
            if not isinstance(actual, str) or not MODEL.fullmatch(actual):
                raise RuntimeError("Unexpected OpenAI judge model")
            if self.model != "gpt-4o" and self.model != actual:
                raise RuntimeError("OpenAI returned a different model snapshot")
            return content, actual, data.get("id")
        finally:
            con.close()

    def score(self, gt, pred):
        if not gt.strip() or not pred.strip():
            return Score("missing_text")
        prompt = self.template.format(gt=gt, pred=pred)
        payload = dict(model=self.model, temperature=self.temperature,
                       store=False, max_completion_tokens=32,
                       messages=[{"role": "user", "content": prompt}])
        for attempt in range(1, 4):
            if attempt > 1:
                time.sleep(2 ** (attempt - 2))
            try:
                raw, actual, rid = self._openai(payload)
            except (_TransientError, OSError, http.client.HTTPException) as exc:
                reason = str(exc) if isinstance(exc, _TransientError) else type(exc).__name__
                last = Score(reason, attempts=attempt)
                continue
            raw = raw if isinstance(raw, str) else ""
            acc = parse_accuracy(raw)
            last = Score("ok" if acc is not None else "invalid_response",
                         accuracy=acc, model=actual, response_id=rid, raw=raw, attempts=attempt)
            if acc is not None:
                return last
        return last
