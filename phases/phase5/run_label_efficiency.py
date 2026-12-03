from __future__ import annotations
import argparse
import json
import sys
import types
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PHASE2 = ROOT / "phases" / "phase2"
sys.path.insert(0, str(PHASE2))

# The supplied Phase 2 snapshot contains an unconditional `del encoder,clf`
# after the SSL branch already deletes those variables. Load a runtime-only
# corrected copy (without modifying Phase 2 files) so baseline sweeps complete.
source_lines = (PHASE2 / "run_phase2.py").read_text(encoding="utf-8").splitlines()
source_lines = [
    line for line in source_lines
    if not (line == "                del encoder,clf")
]
source = "\n".join(source_lines) + "\n"
run_phase2 = types.ModuleType("phase2_runtime_for_phase5")
run_phase2.__file__ = str(PHASE2 / "run_phase2.py")
exec(compile(source, run_phase2.__file__, "exec"), run_phase2.__dict__)

DATASETS = ["motionsense", "pamap2", "uschad", "wisdm"]

def main():
    parser = argparse.ArgumentParser(description="Phase 5: run genuine label-budget sweeps using the Phase 2 protocol.")
    parser.add_argument("--dataset", nargs="+", choices=DATASETS)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--methods", nargs="+", choices=run_phase2.METHOD_NAMES + list(run_phase2.BASELINES),
                        help="Defaults to all ten Phase 2 methods.")
    parser.add_argument("--fractions", nargs="+", type=float, default=[0.01, 0.05, 0.10, 0.20, 0.50])
    parser.add_argument("--seeds", nargs="+", type=int, default=run_phase2.DEFAULT_SEEDS)
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()
    datasets = DATASETS if args.all else args.dataset
    if not datasets:
        parser.error("Use --dataset <name> or --all.")
    if any(not 0 < f < 1 for f in args.fractions):
        parser.error("Every fraction must be strictly between 0 and 1.")
    methods = args.methods or (run_phase2.METHOD_NAMES + list(run_phase2.BASELINES))
    base_out = ROOT / "outputs" / "phase5" / "label_sweep"
    all_rows = []
    original_out = run_phase2.OUT_DIR
    try:
        for fraction in args.fractions:
            tag = f"fraction_{fraction:g}".replace(".", "p")
            run_phase2.OUT_DIR = base_out / tag
            for dataset in datasets:
                cfg_path = PHASE2 / "configs" / f"{dataset}.json"
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                cfg["few_shot_fraction"] = fraction
                print(f"\n=== LABEL BUDGET {fraction:.1%} | {dataset} ===", flush=True)
                run_phase2.run_dataset(dataset, cfg, methods, args.seeds, args.folds)
                csv_path = run_phase2.OUT_DIR / dataset / "runs.csv"
                df = pd.read_csv(csv_path)
                df["label_fraction"] = fraction
                df["label_budget_tag"] = tag
                all_rows.append(df)
    finally:
        run_phase2.OUT_DIR = original_out
    if not all_rows:
        raise RuntimeError("No label-efficiency runs were produced.")
    result = pd.concat(all_rows, ignore_index=True, sort=False)
    out = ROOT / "outputs" / "phase5"
    out.mkdir(parents=True, exist_ok=True)
    result.to_csv(out / "label_efficiency_runs.csv", index=False)
    print(f"\nSaved genuine multi-N sweep rows to {out / 'label_efficiency_runs.csv'}")

if __name__ == "__main__":
    main()
