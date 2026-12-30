import math
import re

PROTOCOL = "binary-gamma-v1"
TAU = -1.6
GRID = (-2.0, -1.8, TAU, -1.4, -1.2)
CHANNELS = {"phd": ("image",), "pubmedqa": ("passage_line",), "cmm": ("audio", "video")}


def relevant_channel(dataset, question):
    if dataset != "cmm":
        return CHANNELS[dataset][0]
    match = re.match(r"^\s*Did you (hear|see)\b", question, re.I)
    if not match:
        raise ValueError("CMM question does not specify hear/see")
    return {"hear": "audio", "see": "video"}[match.group(1).lower()]


def system_for_channel(system, channel):
    rule = "3. Judgment must be based ONLY on what is audible."
    if channel not in CHANNELS["cmm"] or system.count(rule) != 1:
        raise ValueError("expected CMM v1 system and a single queried channel")
    if channel == "audio":
        return system
    return system.replace(rule, "3. Judgment must be based ONLY on what is visible in the video.")


def _difference(pair):
    yes, no = pair
    if not all(math.isfinite(v) for v in (yes, no, yes - no)):
        raise ValueError("a decision requires finite Yes and No scores")
    return yes - no


def initial(full):
    return "yes" if _difference(full) >= 0 else "no"


def decide(full, ablated, tau=TAU):
    """Use [Yes, No] scores and compute gamma directly to preserve exact threshold ties."""
    if not math.isfinite(tau):
        raise ValueError("nonfinite threshold")
    candidate = initial(full)
    direction = 1 if candidate == "yes" else -1
    margin = direction * _difference(full)
    gamma = -direction * _difference(ablated)
    evidence = margin + gamma
    triggered = gamma < tau
    flip = triggered and evidence < 0
    alternative = "no" if candidate == "yes" else "yes"
    return dict(candidate=candidate, final=alternative if flip else candidate,
                F=margin, E=evidence, gamma=gamma, tau=tau, triggered=triggered,
                intervened=int(flip))


def decision_slot(prefix, token, dataset):
    """Locate a bare answer or a class slot, without matching words in a rationale."""
    prefix = prefix.strip()
    allowed = {"yes", "no", "maybe"} if dataset == "pubmedqa" else {"yes", "no"}
    if token.strip().lower() not in allowed:
        return False
    if not prefix:
        return True
    if dataset == "pubmedqa":
        return bool(re.fullmatch(r"(?:final\s+)?answer\s*:\s*\[?|\[", prefix, re.I))
    return bool(re.search(r"\\boxed\{\{?$|(?:^|\n)\s*(?:judgment|(?:final )?answer)\s*:\s*\[?$",
                          prefix, re.I))


def prompts(dataset, item, run):
    from .backbone.prompts import get_system_prompt, get_user_prompt
    system = get_system_prompt(dataset, run["prompt"])
    if dataset == "cmm" and run["arm"] == "gamma":
        system = system_for_channel(system, relevant_channel(dataset, item["question"]))
    user = get_user_prompt(item["question"], dataset, run["prompt"], passage=item.get("passage"))
    return system, user


def validate_prediction(row):
    ds, config, cf = row["dataset"], row["run"], row["cf"]
    if config["protocol"] != PROTOCOL or row.get("status") != "success" or not row["uid"]:
        raise ValueError("not a complete binary-gamma record")
    if cf["dec_index"] != len(cf["prefix_ids"]) or cf["dec_index"] < 0:
        raise ValueError("decision prefix does not match its recorded position")
    if len(set(cf["class_ids"])) != 2 or cf["forced_token"] != cf["class_ids"][int(cf["final"] == "no")]:
        raise ValueError("forced class token does not match recorded judgment")
    if "token_ids" in row:
        ids, d = row["token_ids"], cf["dec_index"]
        if ids[:d] != cf["prefix_ids"] or len(ids) <= d or ids[d] != cf["forced_token"]:
            raise ValueError("stored sequence and decision differ")
    if config["arm"] == "reference":
        if ds != "cmm" or config["prompt"] != "v0" or cf["ablated"]:
            raise ValueError("unexpected reference condition")
        expected = initial(cf["full"])
        if cf["candidate"] != expected or cf["final"] != expected:
            raise ValueError("reference must return its initial judgment")
    else:
        relevant = relevant_channel(ds, row["question"])
        if config["arm"] != "gamma" or config["prompt"] != "v1" or cf["channel"] != relevant:
            raise ValueError("unexpected method condition or channel")
        if set(cf["ablated"]) != set(CHANNELS[ds]):
            raise ValueError("missing or incorrect ablated view")
        for pair in cf["ablated"].values():
            _difference(pair)
        replay = decide(cf["full"], cf["ablated"][relevant], config["tau"])
        if any(cf[key] != value for key, value in replay.items()):
            raise ValueError("online decision and offline replay differ")
    if row["pred"] != cf["final"]:
        raise ValueError("output and decision differ")
