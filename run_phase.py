"""Run a HAR pipeline phase from the project root."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PHASES_DIR = ROOT / "phases"


def available_phases() -> list[str]:
    if not PHASES_DIR.exists():
        return []
    return sorted(p.name for p in PHASES_DIR.iterdir() if p.is_dir())


def find_pipeline_script(phase_dir: Path, phase_name: str) -> Path:
    candidates = [
        phase_dir / f"har_pipeline_{phase_name}.py",
        phase_dir / "har_pipeline.py",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    matches = sorted(phase_dir.glob("har_pipeline*.py"))
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise FileNotFoundError(f"No har_pipeline*.py found in {phase_dir}")
    raise ValueError(f"Multiple pipeline scripts in {phase_dir}: {[m.name for m in matches]}")


def resolve_configs(phase_dir: Path, datasets: list[str] | None, run_all: bool) -> list[Path]:
    configs_dir = phase_dir / "configs"
    if not configs_dir.is_dir():
        raise FileNotFoundError(f"Missing configs directory: {configs_dir}")
    if run_all:
        configs = sorted(configs_dir.glob("*.json"))
        if not configs:
            raise FileNotFoundError(f"No .json configs found in {configs_dir}")
        return configs
    if not datasets:
        raise ValueError("Specify --dataset <name> (one or more) or --all.")
    configs = []
    for ds in datasets:
        cfg = configs_dir / f"{ds}.json"
        if not cfg.is_file():
            avail = [p.stem for p in sorted(configs_dir.glob("*.json"))]
            raise FileNotFoundError(f"Config not found: {cfg}. Available: {avail}")
        configs.append(cfg)
    return configs


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a HAR phase pipeline.")
    parser.add_argument("--phase", help="Phase folder name under phases/, e.g. phase0")
    parser.add_argument("--dataset", nargs="+", help="Dataset config name(s), e.g. pamap2 wisdm")
    parser.add_argument("--all", action="store_true", help="Run all configs in the phase")
    parser.add_argument("--list", action="store_true", help="List available phases and exit")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without running")
    args = parser.parse_args()

    if args.list:
        print("Available phases:", available_phases())
        return
    if not args.phase:
        parser.error("--phase is required unless --list is used.")

    phase_dir = PHASES_DIR / args.phase
    if not phase_dir.is_dir():
        raise FileNotFoundError(f"Phase '{args.phase}' not found. Available: {available_phases()}")

    script = find_pipeline_script(phase_dir, args.phase)
    configs = resolve_configs(phase_dir, args.dataset, args.all)

    for cfg in configs:
        cmd = [sys.executable, str(script), "--config", str(cfg)]
        print(f"[run_phase] {' '.join(cmd)}")
        if not args.dry_run:
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
