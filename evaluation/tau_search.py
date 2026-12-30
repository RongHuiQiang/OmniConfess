import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omniconfess.judgment import CHANNELS
from omniconfess.replay import run_grid


def main():
    parser = argparse.ArgumentParser(description="Replay the five judgment thresholds.", allow_abbrev=False)
    parser.add_argument("--dataset", choices=tuple(CHANNELS), help="Score one dataset instead of all three.")
    parser.add_argument("--input", help="Method JSONL for --dataset.")
    parser.add_argument("--input_dir", help="Search for runs here (default: REPO_ROOT/outputs).")
    parser.add_argument("--repo_root", default=".")
    parser.add_argument("--out", default="tau_search_results.csv", help="Output CSV path.")
    parser.add_argument("--dry_run", action="store_true", help="Print thresholds without scoring.")
    parser.add_argument("--pubmed_labels", help="Eight PubMedQA UID decisions.")
    parser.add_argument("--cmm_reference", help="Optional independent CMM reference JSONL.")
    return run_grid(parser.parse_args())


if __name__ == "__main__":
    main()
