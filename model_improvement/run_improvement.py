#!/usr/bin/env python
"""
run_improvement.py — Reproducible pipeline for the model_improvement study.

This script runs the complete improvement pipeline (Parts 1-8) in order:
  1. Data loading & feature building (Part 3)
  2. Baseline evaluation (Part 2)
  3. Feature engineering validation (Part 3)
  4. Hyperparameter optimization (Part 4)
  5. Feature ablation (Part 5)
  6. Robust validation (Part 6)
  7. Regime analysis (Part 7)
  8. Final report generation (Part 8)

All improvement work is contained under D:/FYP/model_improvement/.
Original project files are NOT modified.

Usage:
    python run_improvement.py [--part N] [--skip-parts N1,N2]

Arguments:
    --part N        Run only part N (1-8)
    --skip-parts    Skip the specified parts (comma-separated)

Random seed: 42 (reproducible)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # D:/FYP
MODULE_ROOT = Path(__file__).resolve().parent  # D:/FYP/model_improvement

for p in (str(ROOT), str(MODULE_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

SEED = 42


def run_script(script_path: Path, description: str, cwd: Path | None = None) -> int:
    """Run a Python script and return its exit code."""
    print(f"\n{'=' * 60}")
    print(f"RUNNING: {description}")
    print(f"Script: {script_path}")
    print(f"{'=' * 60}\n")

    result = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=str(cwd or MODULE_ROOT),
        capture_output=False,
    )
    if result.returncode != 0:
        print(f"\nFAILED: {description} (exit code {result.returncode})")
    else:
        print(f"\nCOMPLETED: {description}")
    return result.returncode


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the model_improvement pipeline (Parts 1-8)"
    )
    parser.add_argument(
        "--part",
        type=int,
        choices=range(1, 9),
        help="Run only part N (1-8)",
    )
    parser.add_argument(
        "--skip-parts",
        type=str,
        default="",
        help="Skip specified parts (comma-separated, e.g. '1,3,5')",
    )
    args = parser.parse_args()

    skip_parts = set()
    if args.skip_parts:
        skip_parts = {int(x.strip()) for x in args.skip_parts.split(",") if x.strip()}

    parts = {
        1: ("audit", "Audit reports already generated (Part 1 complete)"),
        2: (
            MODULE_ROOT / "baselines" / "baseline_evaluation.py",
            "Part 2: Baseline model evaluation",
        ),
        3: (
            MODULE_ROOT / "feature_engineering" / "build_features.py",
            "Part 3: Feature engineering",
        ),
        4: (
            MODULE_ROOT / "optimization" / "optimize.py",
            "Part 4: Controlled model optimization",
        ),
        5: (
            MODULE_ROOT / "ablation" / "ablation_study.py",
            "Part 5: Feature ablation and contribution analysis",
        ),
        6: (
            MODULE_ROOT / "validation" / "robust_validation.py",
            "Part 6: Robust validation and statistical significance",
        ),
        7: (
            MODULE_ROOT / "regime_analysis" / "regime_analysis.py",
            "Part 7: Gold market-regime analysis",
        ),
        8: (None, "Part 8: Final report already generated (this report)"),
    }

    failed_parts = []

    for part_num in range(1, 9):
        if args.part is not None and part_num != args.part:
            continue
        if part_num in skip_parts:
            print(f"\nSkipping Part {part_num} (--skip-parts)")
            continue

        script_path, description = parts[part_num]
        if script_path is None:
            print(f"\n{'=' * 60}")
            print(f"PART {part_num}: {description}")
            print(f"{'=' * 60}")
            continue

        if not script_path.exists():
            print(f"\nWARNING: Script not found: {script_path}")
            failed_parts.append(part_num)
            continue

        exit_code = run_script(script_path, description)
        if exit_code != 0:
            failed_parts.append(part_num)

    # Summary
    print(f"\n{'=' * 60}")
    print("PIPELINE SUMMARY")
    print(f"{'=' * 60}")
    if failed_parts:
        print(f"FAILED PARTS: {failed_parts}")
        sys.exit(1)
    else:
        print("ALL PARTS COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
