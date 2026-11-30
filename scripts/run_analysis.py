"""Command-line entry point for the local analysis pipeline."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline_analysis import run_analysis


def main():
    parser = argparse.ArgumentParser(description="Run Cellpose chloroplast analysis locally.")
    parser.add_argument("--input", required=True, help="Path to input .tif (Z,Y,X)")
    parser.add_argument("--output", required=True, help="Output directory")
    parser.add_argument("--diameter", type=int, default=30)
    parser.add_argument("--change-rate-threshold", type=float, default=0.35)
    parser.add_argument("--min-size", type=int, default=15)
    parser.add_argument("--flow-threshold", type=float, default=0.4)
    parser.add_argument("--stitch-threshold", type=float, default=0.5)
    parser.add_argument("--cellprob-threshold", type=float, default=0.0)
    parser.add_argument("--z-axis", type=int, default=0)
    parser.add_argument("--cpu", action="store_true", help="Force CPU instead of Metal/MPS")
    args = parser.parse_args()

    params = {
        "diameter": args.diameter,
        "change_rate_threshold": args.change_rate_threshold,
        "min_size": args.min_size,
        "flow_threshold": args.flow_threshold,
        "stitch_threshold": args.stitch_threshold,
        "cellprob_threshold": args.cellprob_threshold,
    }

    result = run_analysis(
        args.input,
        args.output,
        params=params,
        z_axis=args.z_axis,
        prefer_gpu=not args.cpu,
    )
    # Force CPU if requested by reloading model is not possible here; print device info instead.
    print("Summary:")
    for key, value in result["summary"].items():
        print(f"  {key}: {value}")
    print("Output files:")
    for key, value in result["files"].items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()