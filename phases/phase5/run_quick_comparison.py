"""Run the canonical 10-method comparison on one dataset, without reducing
any original experiment settings (seeds, folds, epochs, batch sizes, etc.).

Only the dataset scope is narrowed. The nine non-span methods are run by
Phase 2; the updated span_masked_ssl implementation is run by Phase 3 at the
canonical ratio/span settings stored in that dataset's Phase 3 config.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PHASE2_RUNNER = ROOT / "phases" / "phase2" / "run_phase2.py"
PHASE3_RUNNER = ROOT / "phases" / "phase3" / "run_phase3.py"
PHASE5_RUNNER = ROOT / "phases" / "phase5" / "run_phase5.py"
DATASETS = ["motionsense", "pamap2", "uschad", "wisdm"]

# The old Phase 2 span_masked_ssl is excluded. Phase 3 owns the updated method.
PHASE2_METHODS = [
    "simclr", "ts_tcc", "masked_reconstruction", "contrastive_ssl",
    "predictive_ssl", "random_encoder_knn", "supervised_cnn_fewshot",
    "handcrafted_rf", "supervised_cnn_100pct",
]


def run(command: list[str]) -> None:
    print("\n$ " + subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def archive_previous_results(dataset: str) -> Path | None:
    """Preserve prior results before fresh canonical runs; never delete them."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = ROOT / "outputs" / "phase5" / "quick_run_backups" / f"{dataset}_{stamp}"
    moved = False
    for phase in ("phase2", "phase3"):
        result_dir = ROOT / "outputs" / phase / dataset
        if result_dir.exists():
            backup.mkdir(parents=True, exist_ok=True)
            shutil.move(str(result_dir), str(backup / phase))
            moved = True
    return backup if moved else None


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run all 10 methods on one dataset using the ORIGINAL Phase 2/3 "
            "experiment defaults; only the number of datasets is reduced."
        )
    )
    parser.add_argument("--dataset", choices=DATASETS, default="motionsense")
    parser.add_argument(
        "--keep-existing", action="store_true",
        help="Do not archive existing Phase 2/3 outputs before running."
    )
    args = parser.parse_args()

    p2_config = ROOT / "phases" / "phase2" / "configs" / f"{args.dataset}.json"
    p3_config = ROOT / "phases" / "phase3" / "configs" / f"{args.dataset}.json"
    if not p2_config.exists() or not p3_config.exists():
        raise FileNotFoundError(f"Missing original Phase 2/3 config for {args.dataset}.")

    # Read, but do not modify, the canonical Phase 3 method settings.
    p3_cfg = json.loads(p3_config.read_text(encoding="utf-8"))
    canonical_ratio = float(p3_cfg.get("span_mask_ratio", 0.25))
    canonical_span = int(p3_cfg.get("span_length", 16))

    print("=" * 76)
    print(f"10-METHOD COMPARISON | {args.dataset.upper()}")
    print("Original seeds, folds, epochs, batch sizes, learning rates and model settings")
    print(f"Phase 3 canonical span config: mask_ratio={canonical_ratio}, span_length={canonical_span}")
    print(f"Phase 2 methods: {len(PHASE2_METHODS)} | Phase 3 methods: 1")
    print("Only dataset scope is reduced; no training/evaluation defaults are overridden.")
    print("=" * 76)

    if not args.keep_existing:
        backup = archive_previous_results(args.dataset)
        if backup:
            print(f"\nPrevious results preserved at: {backup}", flush=True)

    # Omit --seeds, --folds and --config: each phase uses its original defaults
    # and its own original dataset configuration file.
    run([
        sys.executable, str(PHASE2_RUNNER),
        "--dataset", args.dataset,
        "--method", *PHASE2_METHODS,
    ])
    run([
        sys.executable, str(PHASE3_RUNNER),
        "--dataset", args.dataset,
        "--mask-ratios", str(canonical_ratio),
        "--span-lengths", str(canonical_span),
    ])
    run([
        sys.executable, str(PHASE5_RUNNER),
        "--datasets", args.dataset,
    ])

    out = ROOT / "outputs" / "phase5"
    print("\n" + "=" * 76)
    print("10-METHOD COMPARISON COMPLETE")
    print(f"Main comparison: {out / 'main_table_macro_f1.csv'}")
    print(f"Detailed table:  {out / 'main_table_long.csv'}")
    print(f"All run records: {out / 'all_runs.csv'}")
    print("=" * 76)


if __name__ == "__main__":
    main()
