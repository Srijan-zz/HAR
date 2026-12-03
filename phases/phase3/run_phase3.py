"""
Phase 3 runner: improved span_masked_ssl only.

Reuses Phase 2's cached windows, subject-wise folds, normalization, few-shot
support selection, encoder definition, and downstream linear-probe protocol.
Phase 2 source files are imported; they are not copied or modified.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder

ROOT = Path(__file__).resolve().parents[2]
PHASE2_DIR = ROOT / "phases" / "phase2"
if not PHASE2_DIR.exists():
    raise FileNotFoundError(
        f"Expected Phase 2 at {PHASE2_DIR}. Keep phases/phase3 beside phases/phase2."
    )
sys.path.insert(0, str(PHASE2_DIR))

# Reuse Phase 2 implementations rather than duplicating preprocessing/evaluation.
from run_phase2 import (  # noqa: E402
    cache_path, subject_folds, normalize, fewshot_indices, encode, seed_all
)

METHOD = "span_masked_ssl"
CACHE_DIR = ROOT / "outputs" / "_cache"
OUT_DIR = ROOT / "outputs" / "phase3"
DEFAULT_SEEDS = [42, 123, 456]


from span_masked_ssl import pretrain_phase3


def run_dataset(dataset, cfg, seeds, folds, ratios, span_lengths):
    path = cache_path(dataset)
    pack = np.load(path)
    X = pack["X"].astype(np.float32)
    y = pack["y"].astype(str)
    subjects = pack["subjects"].astype(str)
    if X.ndim != 3:
        raise ValueError(f"Expected [N,T,C] windows, got {X.shape}")

    out = OUT_DIR / dataset
    checkpoint_dir = out / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "runs.csv"

    fields = [
        "dataset", "method", "seed", "fold", "mask_ratio", "span_length",
        "train_subjects", "test_subjects", "train_windows", "few_shot_windows",
        "test_windows", "accuracy", "macro_f1", "pretrain_seconds",
        "probe_seconds", "checkpoint",
    ]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"\n=== PHASE 3: {dataset.upper()} | windows={len(X):,} "
        f"shape={X.shape[1:]} | device={device} ===",
        flush=True,
    )

    for seed in seeds:
        seed_all(seed)
        heldout_folds = subject_folds(subjects, folds, seed)
        for fold_index, test_subjects in enumerate(heldout_folds):
            test_mask = np.isin(subjects, list(test_subjects))
            train_mask = ~test_mask
            X_train, X_test = X[train_mask], X[test_mask]
            y_train, y_test = y[train_mask], y[test_mask]
            train_subject_ids = subjects[train_mask]
            if not len(X_test) or not len(X_train):
                raise ValueError("Empty train/test fold.")

            X_train, X_test, mean, std = normalize(X_train, X_test)
            label_encoder = LabelEncoder()
            y_train_encoded = label_encoder.fit_transform(y_train)
            known = set(label_encoder.classes_.tolist())
            keep = np.asarray([value in known for value in y_test])
            X_test = X_test[keep]
            y_test_encoded = label_encoder.transform(y_test[keep])

            support = fewshot_indices(
                y_train_encoded,
                float(cfg.get("few_shot_fraction", 0.1)),
                seed + fold_index,
            )
            X_support = X_train[support]
            y_support = y_train_encoded[support]

            print(
                f"  seed={seed} fold={fold_index + 1}/{folds}: "
                f"train_sub={len(set(train_subject_ids))} "
                f"test_sub={len(test_subjects)} support={len(support)} "
                f"test={len(X_test)}",
                flush=True,
            )

            for ratio in ratios:
                for span in span_lengths:
                    run_seed = seed + fold_index
                    seed_all(run_seed)
                    run_name = (
                        f"{METHOD}_r{ratio:g}_span{span}_s{seed}_f{fold_index}"
                    )
                    checkpoint = checkpoint_dir / f"{run_name}.pt"
                    print(
                        f"    {METHOD} | mask_ratio={ratio:g} "
                        f"| span_length={span}",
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

                    torch.save(
                        {
                            "method": METHOD,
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
                            "train_subjects": sorted(set(train_subject_ids)),
                            "test_subjects": sorted(test_subjects),
                            "config": cfg,
                        },
                        checkpoint,
                    )

                    accuracy = float(accuracy_score(y_test_encoded, predictions))
                    macro_f1 = float(
                        f1_score(
                            y_test_encoded, predictions,
                            average="macro", zero_division=0
                        )
                    )
                    row = {
                        "dataset": dataset,
                        "method": METHOD,
                        "seed": seed,
                        "fold": fold_index,
                        "mask_ratio": ratio,
                        "span_length": span,
                        "train_subjects": ";".join(sorted(set(train_subject_ids))),
                        "test_subjects": ";".join(sorted(test_subjects)),
                        "train_windows": len(X_train),
                        "few_shot_windows": len(support),
                        "test_windows": len(X_test),
                        "accuracy": accuracy,
                        "macro_f1": macro_f1,
                        "pretrain_seconds": round(pretrain_seconds, 3),
                        "probe_seconds": round(probe_seconds, 3),
                        "checkpoint": str(checkpoint.relative_to(ROOT)),
                    }
                    exists = csv_path.exists()
                    with csv_path.open("a", newline="", encoding="utf-8") as handle:
                        writer = csv.DictWriter(handle, fieldnames=fields)
                        if not exists:
                            writer.writeheader()
                        writer.writerow(row)

                    print(
                        f"      acc={accuracy:.4f} macroF1={macro_f1:.4f} "
                        f"pretrain={pretrain_seconds:.1f}s",
                        flush=True,
                    )
                    del encoder, masker, reconstruction_head, classifier
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

    summarize_phase3(csv_path, out)


def summarize_phase3(csv_path, out):
    import pandas as pd

    frame = pd.read_csv(csv_path)
    summary = frame.groupby(
        ["dataset", "method", "mask_ratio", "span_length"], as_index=False
    ).agg(
        accuracy_mean=("accuracy", "mean"),
        accuracy_std=("accuracy", "std"),
        macro_f1_mean=("macro_f1", "mean"),
        macro_f1_std=("macro_f1", "std"),
        runs=("accuracy", "count"),
        pretrain_seconds_mean=("pretrain_seconds", "mean"),
    )
    summary.to_csv(out / "summary.csv", index=False)
    (out / "summary.json").write_text(
        summary.to_json(orient="records", indent=2), encoding="utf-8"
    )
    print(f"\nSaved {csv_path} and Phase 3 summary files.", flush=True)


def main():
    parser = argparse.ArgumentParser(
        description="Phase 3: improved span_masked_ssl only."
    )
    parser.add_argument(
        "--dataset", nargs="+",
        choices=["motionsense", "pamap2", "uschad", "wisdm"]
    )
    parser.add_argument("--all", action="store_true", help="Run all four datasets.")
    parser.add_argument(
        "--method", choices=[METHOD], default=METHOD,
        help="Phase 3 updates only span_masked_ssl (default)."
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--mask-ratios", nargs="+", type=float)
    parser.add_argument("--span-lengths", nargs="+", type=int)
    parser.add_argument("--config", help="Optional Phase 2-compatible JSON config.")
    args = parser.parse_args()

    datasets = ["motionsense", "pamap2", "uschad", "wisdm"] if args.all else args.dataset
    if not datasets:
        parser.error("Use --dataset <name> or --all")
    if args.folds < 2:
        parser.error("--folds must be at least 2")
    if any(not 0 < value < 1 for value in (args.mask_ratios or [])):
        parser.error("Every mask ratio must be between 0 and 1.")
    if any(value < 1 for value in (args.span_lengths or [])):
        parser.error("Every span length must be >= 1.")

    for dataset in datasets:
        config_path = (
            Path(args.config).resolve() if args.config
            else Path(__file__).resolve().parent / "configs" / f"{dataset}.json"
        )
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
        ratios = args.mask_ratios or cfg.get("phase3_mask_ratios", [0.25, 0.4, 0.6])
        spans = args.span_lengths or cfg.get("phase3_span_lengths", [8, 16, 32])
        print(
            f"\nAblation grid: ratios={ratios}, span_lengths={spans}, "
            f"seeds={args.seeds}, folds={args.folds}",
            flush=True,
        )
        run_dataset(dataset, cfg, args.seeds, args.folds, ratios, spans)


if __name__ == "__main__":
    main()
