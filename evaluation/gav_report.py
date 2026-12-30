"""Offline aggregation of verified Fig. 9 results for Table 1 and Fig. 5(d)."""
import argparse
import csv
import json
import math
import sys
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.eval_unified import UnifiedEvaluator
from evaluation.gav import GAVJudge, MODEL, parse_accuracy, prompt_hash, texts

DATASETS = {"ragtruth": 435, "haloquest": 365, "avhbench": 645}


def load_scores(dataset, path):
    ann = ROOT / "OmniHalluBench" / dataset / "annotations" / (dataset + ".json")
    labels = json.loads(ann.read_text(encoding="utf-8"))
    refs = {item["uid"]: (item["question"], item["answer"]) for item in labels}
    if len(refs) != DATASETS[dataset] or len(refs) != len(labels):
        raise ValueError(f"{dataset}: unexpected annotation count or duplicate UID")
    lookup = {}
    for uid, pair in refs.items():
        lookup[pair] = None if pair in lookup else uid

    scores = {}
    protocols = set()
    missing = None
    evaluator = UnifiedEvaluator(gav="off")
    for i, row in enumerate(evaluator._read_predictions(path), 1):
        if dataset == "haloquest":
            skipped = (row.get("run") or {}).get("missing_image_uids", [])
            if missing is None:
                if not isinstance(skipped, list) or not all(isinstance(u, str) and u in refs for u in skipped):
                    raise ValueError(f"{path}: invalid missing image UIDs")
                missing = sorted(set(skipped))
            if skipped != missing:
                raise ValueError(f"{path} record {i}: inconsistent missing image UIDs")
        gt, pred = texts(row)
        question = row.get("question")
        uid = row.get("uid") or lookup.get((question, gt))
        if (uid not in refs or uid in scores or (question is not None and question != refs[uid][0])
                or gt != refs[uid][1] or not pred.strip()):
            raise ValueError(f"{path} record {i}: unknown, duplicate or inconsistent prediction")
        judge = row.get("gav", {})
        acc = parse_accuracy(judge.get("raw") or "")
        model = judge.get("model") or ""
        requested = judge.get("requested_model")
        if (str(row.get("status", "success")).lower() != "success"
                or judge.get("status") != "ok" or judge.get("mode") != "gpt-4o"
                or not MODEL.fullmatch(model) or requested not in ("gpt-4o", model)
                or judge.get("prompt") != GAVJudge.prompt_id or judge.get("temperature") != GAVJudge.temperature
                or judge.get("prompt_hash") != prompt_hash(GAVJudge.template, gt, pred)
                or acc is None or judge.get("accuracy") != acc
                or row.get("eval_metrics", {}).get("GAVIE-Acc") != acc):
            raise ValueError(f"{path} record {i}: inconsistent, missing or incompatible GAV score")
        protocols.add((model, judge["prompt"], judge["temperature"]))
        scores[uid] = (Decimal(str(acc)), 100 * evaluator._compute_token_f1(pred, gt))
    expected = refs.keys() - set(missing or [])
    if scores.keys() != expected:
        raise ValueError(f"{path}: require all {len(expected)} UIDs, found {len(scores)}")
    if len(protocols) != 1:
        raise ValueError(f"{path}: mixed evaluation protocols")
    return protocols.pop(), scores


def common_protocol(runs):
    protocols = {run[0] for run in runs.values()}
    if len(protocols) != 1:
        raise ValueError("Cannot combine different GAV models or protocols")
    model, prompt, temperature = protocols.pop()
    return {"judge": model, "prompt": prompt, "temperature": temperature}


def macro(files, mad=False):
    required = {"avhbench"} if mad else set(DATASETS)
    if set(files) != required:
        raise ValueError("Use all three datasets, or --mad with only --avhbench")
    runs = {ds: load_scores(ds, path) for ds, path in files.items()}
    summary = common_protocol(runs)
    means = {ds: sum(v[0] for v in scores.values()) / len(scores)
             for ds, (_, scores) in runs.items()}
    summary.update(counts={ds: len(scores) for ds, (_, scores) in runs.items()},
                   gav={ds: float(m) for ds, m in means.items()},
                   avg_gav=float(sum(means.values()) / len(means)))
    return summary


def paired(dataset, base, confidence, confession, out):
    files = {"base": base, "confidence": confidence, "confession": confession}
    runs = {name: load_scores(dataset, path) for name, path in files.items()}
    summary = common_protocol(runs)
    if any(scores.keys() != runs["base"][1].keys() for _, scores in runs.values()):
        raise ValueError("Paired runs must cover identical UIDs")
    summary.update(dataset=dataset, n=len(runs["base"][1]))
    with Path(out).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["uid", "strategy", "delta_gav", "delta_token_f1_pp"])
        for arm in ("confidence", "confession"):
            gav, f1 = [], []
            for uid, (g0, f0) in sorted(runs["base"][1].items()):
                g1, f_1 = runs[arm][1][uid]
                gav.append(g1 - g0)
                f1.append(f_1 - f0)
                writer.writerow([uid, arm, gav[-1], f1[-1]])
            summary[arm] = {"delta_gav": float(sum(gav) / len(gav)),
                            "delta_token_f1_pp": math.fsum(f1) / len(f1)}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="report", required=True)
    table = sub.add_parser("macro", help="Table 1 for one method and backbone")
    for dataset in DATASETS:
        table.add_argument("--" + dataset, type=Path)
    table.add_argument("--mad", action="store_true", help="MAD covers AVHBench only")
    plot = sub.add_parser("paired", help="Fig. 5(d) deltas on one dataset")
    plot.add_argument("--dataset", required=True, choices=DATASETS)
    for name in ("base", "confidence", "confession", "out"):
        plot.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.report == "macro":
        result = macro({ds: getattr(args, ds) for ds in DATASETS if getattr(args, ds)}, args.mad)
    else:
        result = paired(args.dataset, args.base, args.confidence, args.confession, args.out)
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
