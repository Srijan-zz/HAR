"""Scaffold a new HAR phase by cloning an existing phase snapshot."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PHASES_DIR = ROOT / "phases"


def clone_phase(src_name: str, dst_name: str, dry_run: bool = False) -> None:
    src_dir = PHASES_DIR / src_name
    dst_dir = PHASES_DIR / dst_name
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Source phase does not exist: {src_dir}")
    if dst_dir.exists():
        raise FileExistsError(f"Destination phase already exists: {dst_dir}")

    print(f"Cloning {src_dir} -> {dst_dir}")
    if not dry_run:
        shutil.copytree(
            src_dir,
            dst_dir,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
        )

    old_script_name = f"har_pipeline_{src_name}.py"
    new_script_name = f"har_pipeline_{dst_name}.py"
    if (src_dir / old_script_name).is_file():
        print(f"Rename script: {old_script_name} -> {new_script_name}")
        if not dry_run:
            (dst_dir / old_script_name).rename(dst_dir / new_script_name)

    configs_dir = (dst_dir if not dry_run else src_dir) / "configs"
    if configs_dir.is_dir():
        new_output_dir = f"../../outputs/{dst_name}"
        for cfg_path in sorted(configs_dir.glob("*.json")):
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
            data["output_dir"] = new_output_dir
            print(f"Update {dst_name}/configs/{cfg_path.name}: output_dir -> {new_output_dir}")
            if not dry_run:
                cfg_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a new phase from an existing phase.")
    parser.add_argument("--from", dest="src", required=True, help="Source phase name, e.g. phase0")
    parser.add_argument("--to", dest="dst", required=True, help="New phase name, e.g. phase1")
    parser.add_argument("--dry-run", action="store_true", help="Preview changes without writing files")
    args = parser.parse_args()
    clone_phase(args.src, args.dst, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
