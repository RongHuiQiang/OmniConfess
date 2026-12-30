import argparse
import math
import sys
from pathlib import Path

from .backbone.paths import REPO_ROOT
from .judgment import TAU
from .spine_freeform import CHANNELS

VALID = ("phd", "cmm", "pubmedqa", *CHANNELS)


def _freeform_args(ap, ds):
    ap.add_argument("--data_path")
    ap.add_argument("--data_root", help="Dataset directory containing media/")
    ap.add_argument("--output_dir")
    ap.add_argument("--file_name")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--prompt_version", choices=["v1"], default="v1")
    ap.add_argument("--max_new_tokens", type=int, default=512)
    ap.add_argument("--revision_tokens", type=int, default=64,
                    help="Maximum new tokens per replacement")
    ap.add_argument("--tau_edit", type=float, default=-0.5, help="Select tokens with -rho < tau_edit")
    ap.add_argument("--eps", type=float, default=0.1, help="Weak evidence cue for the editor")
    shard_flags = ["--shard"]
    count_flags = ["--nshards"]
    if ds == "haloquest":
        shard_flags.append("--halo_shard")
        count_flags.append("--halo_nshards")
    ap.add_argument(*shard_flags, type=int, default=0)
    ap.add_argument(*count_flags, type=int, default=1)
    ap.add_argument("--dry_run", action="store_true", help="Run at most three examples per shard")
    if ds == "haloquest":
        ap.add_argument("--question_diagnostic", action="store_true",
                        help="Also score the blank-question view for Appendix M.1")
    else:
        ap.set_defaults(question_diagnostic=False)


def _binary_args(ap):
    ap.add_argument('--data_path',   type=str, required=False)
    ap.add_argument('--data_root', help="Dataset directory containing media/")
    ap.add_argument('--output_dir',  type=str, default=None)
    ap.add_argument('--file_name',   type=str, default=None)
    ap.add_argument('--time_path',   type=str, default='./outputs/omniconfess/time')
    ap.add_argument('--seed',        type=int, default=42)
    ap.add_argument('--max_new_tokens', type=int, default=512)
    ap.add_argument('--prompt_version', type=str, default='v1')
    ap.add_argument('--record_process',
                    action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument('--dry_run', action='store_true')
    ap.add_argument('--tau', type=float, default=TAU,
                    help='Binary gamma intervention threshold, strict comparison.')
    ap.add_argument('--decision', choices=['gamma', 'reference'], default='gamma')


def parse_args(argv=None):
    route = argparse.ArgumentParser(add_help=False)
    route.add_argument("--datasets", type=str.lower, choices=VALID, required=True, help=argparse.SUPPRESS)
    ds = route.parse_known_args(argv)[0].datasets
    ap = argparse.ArgumentParser(parents=[route], allow_abbrev=False,
                                 prog=f"python run_confess.py {ds}")
    if ds in CHANNELS:
        _freeform_args(ap, ds)
    else:
        _binary_args(ap)
    args = ap.parse_args(argv)
    root = Path(REPO_ROOT)
    if not args.data_path:
        args.data_path = str(root / "OmniHalluBench" / ds / "annotations" / (ds + ".json"))
    if ds in CHANNELS:
        if not (0 <= args.shard < args.nshards):
            ap.error("require 0 <= shard < nshards")
        if not (1 <= args.max_new_tokens <= 512 and 1 <= args.revision_tokens <= 512):
            ap.error("generation limits must be between 1 and 512")
        if not (math.isfinite(args.tau_edit) and math.isfinite(args.eps) and args.eps >= 0):
            ap.error("expected a finite edit threshold and nonnegative finite epsilon")
    if not args.data_root:
        folder = Path(args.data_path).resolve().parent
        args.data_root = str(folder.parent if folder.name == "annotations" else folder)
    if not args.output_dir:
        args.output_dir = str(root / "outputs" / ("omniconfess_" + ds))
    if not args.file_name:
        args.file_name = ds + "_confess"
    if ds not in CHANNELS:
        if args.decision == "reference" and ds != "cmm":
            ap.error("reference is a separate CMM v0 prompt control")
        expected = "v0" if args.decision == "reference" else "v1"
        if args.prompt_version != expected:
            ap.error(f"{args.decision} requires --prompt_version {expected}")
    return args


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(f"usage: python run_confess.py <{'|'.join(VALID)}> [options]")
        return 0 if argv else 2
    args = parse_args(["--datasets", *argv])
    from .pipeline import dispatch
    dispatch(args)
    return 0
