from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
PHASE2_DIR = PROJECT_ROOT / "phases" / "phase2"
PHASE3_DIR = PROJECT_ROOT / "phases" / "phase3"

# Phase 4 reuses Phase 2's data/evaluation helpers and Phase 3's improved
# span-masked pretrainer. It never invokes any other Phase 2 method/baseline.
for directory in (str(PHASE2_DIR), str(PHASE3_DIR)):
    if directory not in sys.path:
        sys.path.insert(0, directory)

from run_phase2 import (  # noqa: E402
    cache_path,
    encode,
    fewshot_indices,
    normalize,
    seed_all,
    subject_folds,
)
from span_masked_ssl import pretrain_phase3  # noqa: E402

DATASETS = ["motionsense", "pamap2", "uschad", "wisdm"]
METHOD = "span_masked_ssl"
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "phase4"


def random_window_folds(n_windows: int, folds: int, seed: int):
    """K-fold random-window split; subject identity is deliberately ignored."""
    if n_windows < folds:
        raise ValueError(f"{n_windows} windows cannot support {folds} folds.")
    indices = np.arange(n_windows)
    rng = np.random.default_rng(seed)
    rng.shuffle(indices)
    partitions = np.array_split(indices, folds)
    all_indices = np.arange(n_windows)
    result = []
    for test_indices in partitions:
        train_mask = np.ones(n_windows, dtype=bool)
        train_mask[test_indices] = False
        result.append((all_indices[train_mask], test_indices))
    return result


def get_splits(strategy, subjects, folds, seed):
    if strategy == "subject":
        heldout = subject_folds(subjects, folds, seed)
        for test_subjects in heldout:
            test_mask = np.isin(subjects, list(test_subjects))
            yield np.flatnonzero(~test_mask), np.flatnonzero(test_mask)
    elif strategy == "random_window":
        yield from random_window_folds(len(subjects), folds, seed)
    else:
        raise ValueError(f"Unknown split strategy: {strategy}")


def evaluate_fold(
    dataset, cfg, X, y, subjects, train_idx, test_idx, seed, fold_index,
    split_strategy, mask_ratios, span_lengths, out_dir, device,
):
    X_train_raw, X_test_raw = X[train_idx], X[test_idx]
    y_train_raw, y_test_raw = y[train_idx], y[test_idx]
    train_subjects = sorted(set(subjects[train_idx].tolist()))
    test_subjects = sorted(set(subjects[test_idx].tolist()))

    if not len(train_idx) or not len(test_idx):
        raise ValueError("A split produced an empty training or test set.")

    # Fit normalization on training windows only, for both split protocols.
    X_train, X_test, mean, std = normalize(X_train_raw, X_test_raw)

    label_encoder = LabelEncoder()
    y_train_encoded = label_encoder.fit_transform(y_train_raw)
    known_classes = set(label_encoder.classes_.tolist())
    keep_test = np.asarray([value in known_classes for value in y_test_raw])
    X_test = X_test[keep_test]
    y_test_encoded = label_encoder.transform(y_test_raw[keep_test])
    if len(X_test) == 0:
        raise ValueError(
            f"{dataset} {split_strategy} fold {fold_index}: test fold has no "
            "classes represented in its training fold."
        )

    support = fewshot_indices(
        y_train_encoded,
        float(cfg.get("few_shot_fraction", 0.1)),
        seed + fold_index,
    )
    X_support = X_train[support]
    y_support = y_train_encoded[support]

    print(
        f"  {split_strategy} seed={seed} fold={fold_index + 1}: "
        f"train={len(train_idx)} test={len(X_test)} "
        f"train_subjects={len(train_subjects)} test_subjects={len(test_subjects)} "
        f"few_shot={len(support)}",
        flush=True,
    )

    rows = []
    for ratio in mask_ratios:
        for span in span_lengths:
            run_seed = seed + fold_index
            seed_all(run_seed)
            run_name = (
                f"{dataset}_{split_strategy}_{METHOD}_r{ratio:g}_span{span}"
                f"_s{seed}_f{fold_index}"
            )
            checkpoint_dir = out_dir / "checkpoints"
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            checkpoint = checkpoint_dir / f"{run_name}.pt"

            print(
                f"    {METHOD} | split={split_strategy} "
                f"| mask_ratio={ratio:g} | span_length={span}",
                flush=True,
            )
            start = time.time()
            encoder, masker, reconstruction_head = pretrain_phase3(
                X_train, cfg, device, run_seed, ratio, span
            )
            pretrain_seconds = time.time() - start

            probe_start = time.time()
            support_features = encode(encoder, X_support, device)
            test_features = encode(encoder, X_test, device)
            classifier = LogisticRegression(
                max_iter=int(cfg.get("probe_max_iter", 1000)),
                class_weight="balanced",
                C=float(cfg.get("probe_C", 1.0)),
                random_state=seed,
            )
            classifier.fit(support_features, y_support)
            predictions = classifier.predict(test_features)
            probe_seconds = time.time() - probe_start

            accuracy = float(accuracy_score(y_test_encoded, predictions))
            macro_f1 = float(
                f1_score(
                    y_test_encoded, predictions,
                    average="macro", zero_division=0,
                )
            )
            torch.save(
                {
                    "method": METHOD,
                    "split_strategy": split_strategy,
                    "encoder_state_dict": encoder.cpu().state_dict(),
                    "mask_token": masker.mask_token.detach().cpu(),
                    "input_channels": int(X.shape[-1]),
                    "sequence_length": int(X.shape[1]),
                    "classes": label_encoder.classes_.tolist(),
                    "mean": mean,
                    "std": std,
                    "seed": seed,
                    "fold": fold_index,
                    "mask_ratio": float(ratio),
                    "span_length": int(span),
                    "train_subjects": train_subjects,
                    "test_subjects": test_subjects,
                    "train_indices": train_idx,
                    "test_indices": test_idx,
                    "config": cfg,
                },
                checkpoint,
            )

            rows.append({
                "dataset": dataset,
                "method": METHOD,
                "split_strategy": split_strategy,
                "seed": seed,
                "fold": fold_index,
                "mask_ratio": float(ratio),
                "span_length": int(span),
                "train_subjects": ";".join(train_subjects),
                "test_subjects": ";".join(test_subjects),
                "train_windows": len(train_idx),
                "few_shot_windows": len(support),
                "test_windows": len(X_test),
                "accuracy": accuracy,
                "macro_f1": macro_f1,
                "pretrain_seconds": round(pretrain_seconds, 3),
                "probe_seconds": round(probe_seconds, 3),
                "checkpoint": str(checkpoint.relative_to(PROJECT_ROOT)),
            })
            print(
                f"      acc={accuracy:.4f} macroF1={macro_f1:.4f} "
                f"pretrain={pretrain_seconds:.1f}s",
                flush=True,
            )

            del encoder, masker, reconstruction_head, classifier
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    return rows


def write_summaries(results_csv: Path, out_dir: Path):
    import pandas as pd

    frame = pd.read_csv(results_csv)
    keys = ["dataset", "method", "split_strategy", "mask_ratio", "span_length"]
    summary = frame.groupby(keys, as_index=False).agg(
        accuracy_mean=("accuracy", "mean"),
        accuracy_std=("accuracy", "std"),
        macro_f1_mean=("macro_f1", "mean"),
        macro_f1_std=("macro_f1", "std"),
        runs=("accuracy", "count"),
        pretrain_seconds_mean=("pretrain_seconds", "mean"),
    )
    summary.to_csv(out_dir / "summary_by_split.csv", index=False)
    (out_dir / "summary_by_split.json").write_text(
        summary.to_json(orient="records", indent=2), encoding="utf-8"
    )

    # Positive gap means random-window evaluation scored higher than the
    # subject-held-out evaluation.
    random_summary = summary[summary["split_strategy"] == "random_window"]
    subject_summary = summary[summary["split_strategy"] == "subject"]
    join_keys = ["dataset", "method", "mask_ratio", "span_length"]
    gap = random_summary.merge(
        subject_summary,
        on=join_keys,
        suffixes=("_random_window", "_subject"),
        how="inner",
        validate="one_to_one",
    )
        
    # Accuracy leakage gap
    gap["accuracy_gap"] = (
        gap["accuracy_mean_random_window"]
        - gap["accuracy_mean_subject"]
    )

    gap["accuracy_gap_percentage_points"] = (
        100.0 * gap["accuracy_gap"]
    )

    # Macro-F1 leakage gap
    gap["macro_f1_gap"] = (
        gap["macro_f1_mean_random_window"]
        - gap["macro_f1_mean_subject"]
    )

    gap["macro_f1_gap_percentage_points"] = (
        100.0 * gap["macro_f1_gap"]
    )

    gap.to_csv(out_dir / "leakage_gap.csv", index=False)
    (out_dir / "leakage_gap.json").write_text(
        gap.to_json(orient="records", indent=2), encoding="utf-8"
    )
    print(
        f"\nSaved {results_csv}, summary_by_split.csv, and leakage_gap.csv.",
        flush=True,
    )


def run_dataset(dataset, cfg, seeds, folds, mask_ratios, span_lengths, strategies):
    pack = np.load(cache_path(dataset))
    X = pack["X"].astype(np.float32)
    y = pack["y"].astype(str)
    subjects = pack["subjects"].astype(str)
    if X.ndim != 3:
        raise ValueError(f"Expected [N,T,C] windows, got {X.shape}")
    if len(X) != len(y) or len(X) != len(subjects):
        raise ValueError("Cached X, y, and subjects arrays have inconsistent lengths.")

    out_dir = OUTPUT_ROOT / dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    results_csv = out_dir / "runs.csv"
    fields = [
        "dataset", "method", "split_strategy", "seed", "fold", "mask_ratio",
        "span_length", "train_subjects", "test_subjects", "train_windows",
        "few_shot_windows", "test_windows", "accuracy", "macro_f1",
        "pretrain_seconds", "probe_seconds", "checkpoint",
    ]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"\n=== PHASE 4: {dataset.upper()} | method={METHOD} | "
        f"windows={len(X):,} shape={X.shape[1:]} | device={device} ===",
        flush=True,
    )

    # Append-safe resume behavior: skip exact completed run keys.
    completed = set()
    if results_csv.exists():
        with results_csv.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                completed.add((
                    row["split_strategy"], int(row["seed"]), int(row["fold"]),
                    float(row["mask_ratio"]), int(row["span_length"]),
                ))

    for seed in seeds:
        for strategy in strategies:
            splits = list(get_splits(strategy, subjects, folds, seed))
            for fold_index, (train_idx, test_idx) in enumerate(splits):
                pending_ratios = [
                    ratio for ratio in mask_ratios
                    if any((strategy, seed, fold_index, float(ratio), int(span))
                           not in completed for span in span_lengths)
                ]
                if not pending_ratios:
                    continue
                rows = evaluate_fold(
                    dataset, cfg, X, y, subjects, train_idx, test_idx,
                    seed, fold_index, strategy, pending_ratios, span_lengths,
                    out_dir, device,
                )
                new_rows = [
                    row for row in rows
                    if (row["split_strategy"], row["seed"], row["fold"],
                        row["mask_ratio"], row["span_length"]) not in completed
                ]
                if new_rows:
                    exists = results_csv.exists()
                    with results_csv.open("a", newline="", encoding="utf-8") as handle:
                        writer = csv.DictWriter(handle, fieldnames=fields)
                        if not exists:
                            writer.writeheader()
                        writer.writerows(new_rows)
                    for row in new_rows:
                        completed.add((
                            row["split_strategy"], row["seed"], row["fold"],
                            row["mask_ratio"], row["span_length"],
                        ))

    write_summaries(results_csv, out_dir)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Phase 4 leakage experiment: Phase 3 span_masked_ssl only, "
            "random-window vs subject-wise splits."
        )
    )
    parser.add_argument("--dataset", nargs="+", choices=DATASETS)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--mask-ratios", nargs="+", type=float)
    parser.add_argument("--span-lengths", nargs="+", type=int)
    parser.add_argument(
        "--split-strategies", nargs="+",
        choices=["random_window", "subject"],
        default=["random_window", "subject"],
    )
    parser.add_argument("--config", help="Optional JSON config override (one dataset).")
    args = parser.parse_args()

    datasets = DATASETS if args.all else args.dataset
    if not datasets:
        parser.error("Use --dataset <name> or --all.")
    if args.folds < 2:
        parser.error("--folds must be at least 2.")
    if len(set(args.split_strategies)) != len(args.split_strategies):
        parser.error("Do not repeat split strategies.")
    if args.mask_ratios and any(not 0 < value < 1 for value in args.mask_ratios):
        parser.error("Every mask ratio must be between 0 and 1.")
    if args.span_lengths and any(value < 1 for value in args.span_lengths):
        parser.error("Every span length must be >= 1.")

    for dataset in datasets:
        config_path = (
            Path(args.config).resolve() if args.config
            else HERE / "configs" / f"{dataset}.json"
        )
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
        ratios = args.mask_ratios or cfg.get(
            "phase3_mask_ratios", [0.25, 0.4, 0.6]
        )
        spans = args.span_lengths or cfg.get(
            "phase3_span_lengths", [8, 16, 32]
        )
        print(
            f"\nExperiment grid: ratios={ratios}, spans={spans}, "
            f"seeds={args.seeds}, folds={args.folds}, "
            f"splits={args.split_strategies}",
            flush=True,
        )
        run_dataset(
            dataset, cfg, args.seeds, args.folds, ratios, spans,
            args.split_strategies,
        )


if __name__ == "__main__":
    main()
