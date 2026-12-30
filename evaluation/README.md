# Evaluation

Run from the repository root. Use one file per run and include the dataset name in the filename. Provide `uid`, `gt` and `pred`. Generation also accepts `final_pred`.

## Judgment

Yes-F1 and Idx follow Eqs. 38–39. Maybe predictions count as errors. To score all 468 PubMedQA items, pass the [mapping for the eight Maybe labels](pubmedqa_candidate_labels.json) via `--pubmed_labels`.

```bash
labels=evaluation/pubmedqa_candidate_labels.json
python evaluation/eval_unified.py --pubmed_labels "$labels" \
  --target_files outputs/omniconfess_pubmedqa/pubmedqa_confess_binary-gamma-v1_gamma.jsonl
```

Correction requires `γ < −1.6` and `E < 0` by default. Replay averages three complete runs, one per task, before rounding. Use a new CSV path.

```bash
python run_confess.py cmm --decision reference --prompt_version v0
python evaluation/tau_search.py --input_dir outputs --pubmed_labels "$labels" \
  --cmm_reference outputs/omniconfess_cmm/cmm_confess_binary-gamma-v1_reference.jsonl \
  --out sensitivity.csv
```

CMM uses v0 for the independent reference and the initial v1 judgment for the matched control. Run `python evaluation/tau_search.py --dry_run` to list the five thresholds.

Full scores include the tuning subsets (Appendix L). Early prompt analyses covered CMM, PhD and the original Yes/No subset of PubMedQA.

## Generation

Merge shards before scoring. HaloQuest skips and logs missing images. Token-F1 scores empty token lists as zero.

```bash
python evaluation/eval_unified.py --target_files outputs/omniconfess_ragtruth/ragtruth_confess_freeform_v1.jsonl
```

GAV is off by default. `--gav gpt-4o` uses `OPENAI_API_KEY` to send predictions and references to OpenAI. Charges may apply. Pin a snapshot with `--gav-model`.

Use `python evaluation/gav_report.py macro --help` for dataset averages or replace `macro` with `paired` for per-UID comparisons. Paired runs require identical UIDs and judge settings.

## Localization

```bash
python evaluation/eval_unified.py --localization --target_files A.jsonl B.jsonl
```

Average precision pools `span_scores` and `span_labels`. Comparisons require matching `uid` or `id` and `span_ids`.
