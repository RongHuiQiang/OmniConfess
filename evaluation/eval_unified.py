import os
import json
import csv
import glob
import math
import random
import string
import sys
from pathlib import Path
from collections import Counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omniconfess.backbone.evalio import parse_judgment, read_records
from omniconfess.judgment import PROTOCOL
from omniconfess.replay import benchmark, binary_metrics, load_rows

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "because", "as", "what",
    "which", "this", "that", "these", "those", "then", "just", "so", "than",
    "such", "both", "through", "about", "for", "is", "are", "was", "were",
    "of", "while", "during", "to", "in", "on", "at", "by", "with", "it", "there"
}


class UnifiedEvaluator:
    def __init__(self, *, pubmed_labels=None, gav="off", gav_model=None):
        self.pubmed_labels = pubmed_labels
        self.gav_mode = gav if gav is not None else "off"
        if self.gav_mode not in ("off", "gpt-4o"):
            raise ValueError("Unknown GAV mode")
        if gav_model and self.gav_mode != "gpt-4o":
            raise ValueError("--gav-model requires --gav gpt-4o")
        self.gav_model = gav_model
        self._judge = None

    def _get_value(self, item, keys):
        for k in keys:
            if k in item and item[k] is not None:
                return str(item[k])
        return ""

    @staticmethod
    def _bootstrap_ci(scores, n_boot=2000, alpha=0.05, seed=42):
        rng = random.Random(seed)
        n = len(scores)
        means = sorted(sum(rng.choices(scores, k=n)) / n for _ in range(n_boot))
        return means[int(alpha / 2 * n_boot)], means[int((1 - alpha / 2) * n_boot)]

    MAYBE = 2

    def _parse_yesno_answer(self, text):
        return {'yes': 1, 'no': 0, 'maybe': self.MAYBE}.get(parse_judgment(text))

    def evaluate_judgment_tasks(self, file_path, save_single=False):
        data = self._read_predictions(file_path)
        name = os.path.basename(file_path)
        print(f"\n[eval] {name}")
        revised = "protocol" in (data[0].get("run") or {})
        pubmed = "pubmedqa" in name.lower() or data[0].get("dataset") == "pubmedqa"
        if revised:
            first = data[0]
            data = list(load_rows(file_path, first["dataset"], first["run"]["arm"],
                                  self.pubmed_labels).values())
        elif PROTOCOL in name:
            raise ValueError("missing run metadata")
        elif pubmed:
            _, truth = benchmark("pubmedqa", self.pubmed_labels)
            if (len(data) != len(truth) or {r["uid"] for r in data} != truth.keys()
                    or any(r.get("status", "success") != "success" for r in data)):
                raise ValueError("require all 468 unique, successful PubMedQA UIDs")
            for r in data:
                r["gt"] = truth[r["uid"]]
        grouped = {"Overall": {"y_true": [], "y_pred": []}}
        scored = []

        for i, item in enumerate(data, 1):
            where = f"{name} row {i} ({item.get('uid', item.get('id', '-'))})"
            status = str(item.get('status', 'success')).lower()
            if status != "success":
                raise ValueError(f"{where}: unsuccessful judgment ({status})")
            gt_val  = self._get_value(item, ['gt', 'answer', 'label', 'ground_truth'])
            pred_raw = self._get_value(item, ['pred', 'response', 'output'])
            gt = self._parse_yesno_answer(gt_val)
            pred = self._parse_yesno_answer(pred_raw)
            if gt is None or pred is None:
                field = "ground truth" if gt is None else "prediction"
                raise ValueError(f"{where}: missing or unrecognized {field}")
            group_key = self._get_value(item, ['sub_category', 'task']) or "Default"
            if gt == self.MAYBE:
                raise ValueError("unresolved truth label; provide a UID mapping for PubMedQA")
            item["eval_metrics"] = {
                "Ground_Truth": gt, "Prediction": pred,
                "Is_Correct": int(gt == pred),
                "Group": group_key, "Status": status,
                "Undecidable": 0,
            }
            scored.append(item)
            pred_bin = (1 - gt) if pred == self.MAYBE else pred
            grouped["Overall"]["y_true"].append(gt)
            grouped["Overall"]["y_pred"].append(pred_bin)
            if group_key not in grouped:
                grouped[group_key] = {"y_true": [], "y_pred": []}
            grouped[group_key]["y_true"].append(gt)
            grouped[group_key]["y_pred"].append(pred_bin)

        if save_single:
            out = Path(file_path).with_name(Path(file_path).stem + "_single_scored.jsonl")
            with open(out, 'w', encoding='utf-8') as f:
                for d in scored:
                    f.write(json.dumps(d, ensure_ascii=False) + '\n')
            print(f"[ok] per-sample results -> {out}")

        results = []
        for cat in sorted(grouped, key=lambda x: (x != "Overall", x)):
            yt, yp = grouped[cat]["y_true"], grouped[cat]["y_pred"]
            if not yt:
                continue
            scores = binary_metrics(("yes" if t else "no", "yes" if y else "no")
                                    for t, y in zip(yt, yp))
            results.append({
                "File Name": f"{name} [{cat}]",
                "Samples": scores["n"],
                "Yes-F1": round(scores["Yes-F1"], 2),
                "PhD-Index": round(scores["Idx"], 2),
            })
        return results

    def _compute_token_f1(self, pred, gt):
        def tokens(s):
            s = str(s).lower().translate(str.maketrans('', '', string.punctuation))
            return [w for w in s.split() if w not in STOPWORDS and w.strip()]
        p_t, g_t = tokens(pred), tokens(gt)
        if not p_t or not g_t:
            return 0.0
        common = Counter(p_t) & Counter(g_t)
        hit = sum(common.values())
        p = hit / len(p_t)
        r = hit / len(g_t)
        return (2 * p * r) / (p + r) if (p + r) > 0 else 0.0

    _read_predictions = staticmethod(read_records)

    def evaluate_descriptive_tasks(self, file_path, save_single=False):
        from dataclasses import asdict
        from evaluation.gav import GAVJudge, Score, prompt_hash, texts
        path = Path(file_path)
        name = path.name
        data = self._read_predictions(path)
        seen = set()
        for row in data:
            uid = row.get("uid", row.get("id"))
            if uid is not None and str(uid).strip():
                if str(uid) in seen:
                    raise ValueError(f"{name}: duplicate prediction ID")
                seen.add(str(uid))
        if self.gav_mode != "off" and self._judge is None:
            self._judge = GAVJudge(model=self.gav_model)
        judge = self._judge
        base_f1s, rep_f1s, edited_flags = [], [], []
        acc_scores = []
        actual_models = set()
        try:
            from tqdm import tqdm
        except ImportError:
            iterator = data
        else:
            iterator = tqdm(data, desc=f"Token-F1 / {self.gav_mode} ({name})")

        for item in iterator:
            status = str(item.get("status", "success")).lower()
            gt, final = texts(item)
            base = self._get_value(item, ["base_pred"])
            has_answer = any(item.get(k) is not None for k in
                             ("final_pred", "repaired_pred", "pred", "response", "output"))
            valid_row = status == "success" and gt.strip() and has_answer
            rf = self._compute_token_f1(final, gt) if valid_row else None
            if rf is not None:
                rep_f1s.append(rf)
                if base.strip():
                    base_f1s.append(self._compute_token_f1(base, gt))
                    edited_flags.append(bool(item.get("edited", False)))

            if judge is None:
                score = Score("off")
            elif status != "success":
                score = Score("generation_failed")
            else:
                score = judge.score(gt, final)
            if score.accuracy is not None:
                acc_scores.append(score.accuracy)
                actual_models.add(score.model)
                if len(actual_models) > 1:
                    raise RuntimeError("Judge changed within a file. Pin a single model snapshot.")
            item["eval_metrics"] = {
                "Token-F1": round(rf * 100, 2) if rf is not None else None,
                "GAVIE-Acc": score.accuracy,
                "Status": status,
            }
            item["gav"] = dict(asdict(score), mode=self.gav_mode,
                               requested_model=judge.model if judge else None,
                               prompt=judge.prompt_id if judge else None,
                               temperature=judge.temperature if judge else None,
                               prompt_hash=prompt_hash(judge.template, gt, final) if judge else None)

        if save_single:
            label = "" if judge is None else "_" + self.gav_mode
            out = path.with_name(f"{path.stem}{label}_single_scored.jsonl")
            with out.open("w", encoding="utf-8") as stream:
                for row in data:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"[ok] per-sample results -> {out}")

        n = len(rep_f1s)
        complete = n == len(data)
        if not complete:
            print(f"[incomplete] {name}: {n}/{len(data)} valid Token-F1 rows. Mean unavailable.")
        mean_rep = 100 * sum(rep_f1s) / n if complete else None
        mean_base = 100 * sum(base_f1s) / n if complete and len(base_f1s) == n else None
        valid = len(acc_scores)
        result = {
            "File Name": name, "Samples": n,
            "Token-F1": round(mean_rep, 2) if complete else None,
            "GAVIE-Acc": math.fsum(acc_scores) / len(data) if valid == len(data) else None,
            "GAV-Mode": self.gav_mode,
            "GAV-Requested": judge.model if judge else None,
            "GAV-Model": next(iter(actual_models), None),
            "GAV-Prompt": judge.prompt_id if judge else None,
            "GAV-Total": len(data), "GAV-Valid": valid,
            "GAV-Missing": len(data) - valid if judge else None,
        }
        if judge and valid < len(data):
            print(f"[incomplete] {name}: {valid}/{len(data)} valid GAV scores. Mean unavailable.")
        if mean_base is not None:
            delta = mean_rep - mean_base
            per = [100 * (r - b) for r, b in zip(rep_f1s, base_f1s)]
            lo, hi = self._bootstrap_ci(per)
            result.update({
                "base Token-F1": round(mean_base, 2),
                "Delta": round(delta, 2),
                "CI-lo": round(lo, 2),
                "CI-hi": round(hi, 2),
                "Edited": sum(edited_flags),
            })
            eb = [b for b, e in zip(base_f1s, edited_flags) if e]
            er = [r for r, e in zip(rep_f1s, edited_flags) if e]
            if eb:
                ed_delta = 100 * sum(er) / len(er) - 100 * sum(eb) / len(eb)
                lo_ed, hi_ed = self._bootstrap_ci(
                    [100 * (r - b) for r, b in zip(er, eb)])
                result.update({"Delta-edited": round(ed_delta, 2),
                               "CI-lo-edited": round(lo_ed, 2), "CI-hi-edited": round(hi_ed, 2)})
        return [result]

    def evaluate_localization_tasks(self, file_path, save_single=False, *, reference=None):
        """Use a shared reference for a comparison across methods."""
        from sklearn.metrics import average_precision_score

        data = self._read_predictions(file_path)
        name = os.path.basename(file_path)
        all_scores, all_labels = [], []
        candidates = {}

        def checked_id(value, where):
            if type(value) not in (str, int) or not str(value).strip():
                raise ValueError(f"{where}: expected a nonempty string or integer ID")
            return str(value)

        for i, item in enumerate(data, 1):
            where = f"{name} row {i}"
            scores, labels = item.get("span_scores"), item.get("span_labels")
            if str(item.get("status", "success")).lower() != "success":
                raise ValueError(f"{where}: unsuccessful localization")
            if not (isinstance(scores, list) and scores and isinstance(labels, list)
                    and len(labels) == len(scores)):
                raise ValueError(f"{where}: expected nonempty aligned span_scores and span_labels")
            if any(type(s) not in (int, float) or not math.isfinite(s) for s in scores):
                raise ValueError(f"{where}: expected finite span scores")
            if any(label not in (0, 1) for label in labels):
                raise ValueError(f"{where}: expected binary span labels")

            uid = item.get("uid", item.get("id"))
            ids = item.get("span_ids")
            if reference is not None and (uid is None or ids is None):
                raise ValueError(f"{where}: comparison requires uid or id and span_ids")
            if uid is not None:
                uid = checked_id(uid, where)
                if uid in candidates:
                    raise ValueError(f"{where}: duplicate sample ID {uid}")
                candidates[uid] = {}
            if ids is not None:
                if not isinstance(ids, list) or len(ids) != len(scores):
                    raise ValueError(f"{where}: misaligned span_ids")
                spans = {checked_id(k, where): label for k, label in zip(ids, labels)}
                if len(spans) != len(ids):
                    raise ValueError(f"{where}: duplicate span ID")
                if uid is not None:
                    candidates[uid] = spans
            all_scores.extend(scores)
            all_labels.extend(labels)
            item["eval_metrics"] = {}

        if reference is not None:
            if not reference:
                reference.update(candidates)
            elif candidates != reference:
                uid = next(u for u in reference.keys() | candidates.keys()
                           if candidates.get(u) != reference.get(u))
                raise ValueError(f"{name}: sample, span IDs or labels differ for {uid}")

        if save_single:
            out = Path(file_path).with_name(Path(file_path).stem + "_single_scored.jsonl")
            with out.open('w', encoding='utf-8') as f:
                for row in data:
                    f.write(json.dumps(row, ensure_ascii=False) + '\n')
            print(f"[ok] per-sample results -> {out}")

        auprc = None
        if any(all_labels):
            auprc = round(average_precision_score(all_labels, all_scores) * 100, 2)
        else:
            print(f"[warn] {name}: no positive spans found.")
        return [{"File Name": name, "Samples": len(data), "Spans": len(all_labels), "AUPRC": auprc}]

FREEFORM_HEADERS = [
    "File Name", "Samples", "Token-F1", "GAVIE-Acc", "GAV-Mode",
    "GAV-Requested", "GAV-Model", "GAV-Prompt", "GAV-Total", "GAV-Valid", "GAV-Missing",
    "base Token-F1", "Delta", "CI-lo", "CI-hi", "Edited",
    "Delta-edited", "CI-lo-edited", "CI-hi-edited",
]


def _freeform_csv(dataset, mode):
    return Path(f"descriptive_{dataset}_{mode}.csv")


def _check_summary(path):
    if path.exists():
        with path.open(newline="", encoding="utf-8") as fh:
            existing = next(csv.reader(fh), None)
        if existing is not None and existing != FREEFORM_HEADERS:
            raise ValueError(f"{path}: incompatible CSV header. Use a new output directory.")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(
        description="Unified scorer for OmniConfess outputs.")
    parser.add_argument('--target_folder', type=str, default=None,
                        help="Score every file in this folder (auto-routed by name).")
    parser.add_argument('--target_files', type=str, nargs='+', default=None,
                        help="Score one or more specific files.")
    parser.add_argument("--pubmed_labels", help="Eight PubMedQA UID decisions for the 468-item protocol")
    parser.add_argument("--gav", choices=("off", "gpt-4o"), default="off",
                        help="Score factual accuracy with GPT-4o and the Figure 9 prompt.")
    parser.add_argument("--gav-model", help="Pin a GPT-4o snapshot, e.g. gpt-4o-2024-08-06")
    parser.add_argument("--freeform-dataset", choices=("ragtruth", "haloquest", "avhbench"),
                        help="Explicit dataset for free-form files without a dataset in their name.")
    parser.add_argument("--localization", action="store_true", help="Score explicit span files as one comparison")
    args = parser.parse_args()
    if args.localization and (not args.target_files or args.freeform_dataset or args.gav != "off"):
        parser.error("--localization requires --target_files without --freeform-dataset or --gav gpt-4o")
    if args.gav_model and args.gav != "gpt-4o":
        parser.error("--gav-model requires --gav gpt-4o")
    if args.freeform_dataset and not args.target_files:
        parser.error("--freeform-dataset requires explicit --target_files")

    if not args.target_folder and not args.target_files:
        parser.error("provide --target_folder or --target_files")

    evaluator = UnifiedEvaluator(gav=args.gav, gav_model=args.gav_model,
                                 pubmed_labels=args.pubmed_labels)

    files = (args.target_files or
             glob.glob(os.path.join(args.target_folder, "*.json*")))

    all_reports: dict = {}
    incomplete = False
    freeform_count = 0

    jobs = []
    for f in files:
        if "_scored" in Path(f).stem and not args.target_files:
            continue
        n = os.path.basename(f).lower()
        if args.localization:
            mode, cat = "localization", "localization"
        elif args.freeform_dataset:
            mode, cat = "descriptive", args.freeform_dataset
        elif any(k in n for k in ("cmm",)):       mode, cat = "judgement", "cmm"
        elif any(k in n for k in ("phd",)):        mode, cat = "judgement", "phd"
        elif any(k in n for k in ("pubmedqa",)):   mode, cat = "judgement", "pubmedqa"
        elif any(k in n for k in ("ragtruth",)):   mode, cat = "descriptive", "ragtruth"
        elif any(k in n for k in ("halo",)):       mode, cat = "descriptive", "haloquest"
        elif any(k in n for k in ("avh",)):        mode, cat = "descriptive", "avhbench"
        elif any(k in n for k in ("local", "span", "auprc")):
                                                   mode, cat = "localization", "localization"
        else:
            if args.target_files:
                parser.error(f"Unknown input {n}. Specify the dataset in the filename or use --freeform-dataset or --localization.")
            continue

        jobs.append((mode, cat, f))

    for cat in sorted({cat for mode, cat, _ in jobs if mode == "descriptive"}):
        _check_summary(_freeform_csv(cat, args.gav))

    span_reference = {} if sum(mode == "localization" for mode, _, _ in jobs) > 1 else None
    for mode, cat, f in jobs:
        key = (mode, cat)
        all_reports.setdefault(key, [])
        if mode == "judgement":
            rows = evaluator.evaluate_judgment_tasks(f, save_single=True)
        elif mode == "localization":
            rows = evaluator.evaluate_localization_tasks(f, save_single=True, reference=span_reference)
        else:
            rows = evaluator.evaluate_descriptive_tasks(f, save_single=True)
            freeform_count += 1
            incomplete |= rows[0]["Token-F1"] is None or bool(rows[0]["GAV-Missing"])
        all_reports[key].extend(rows)

    for (mode, cat), rows in all_reports.items():
        if not rows:
            continue
        fname = _freeform_csv(cat, args.gav) if mode == "descriptive" else f"{mode}_{cat}.csv"
        if mode == "judgement":
            headers = ["File Name", "Samples", "Yes-F1", "PhD-Index"]
        elif mode == "descriptive":
            _check_summary(fname)
            headers = FREEFORM_HEADERS
        else:
            headers = list(dict.fromkeys(k for r in rows for k in r))
        with open(fname, 'a', newline='', encoding='utf-8') as fh:
            w = csv.DictWriter(fh, fieldnames=headers, extrasaction='ignore')
            if fh.tell() == 0:
                w.writeheader()
            w.writerows(rows)
        print(f"[ok] {fname}")

    if args.gav != "off" and not freeform_count:
        parser.error("No free-form prediction files found")
    if incomplete:
        raise SystemExit(2)
