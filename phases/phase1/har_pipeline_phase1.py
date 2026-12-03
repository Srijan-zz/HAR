from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder

# Reuse Phase 0 data loading, windowing, normalization, model and SSL pretraining.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
PHASE0_DIR = Path(__file__).resolve().parents[1] / "phase0"
sys.path.insert(0, str(PHASE0_DIR))
import har_pipeline_phase0 as phase0  # noqa: E402


def extract_embeddings(encoder, windows: np.ndarray, device: torch.device,
                       batch_size: int = 512) -> np.ndarray:
    """Extract representations without updating the pretrained encoder."""
    encoder.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(windows), batch_size):
            batch = torch.from_numpy(windows[start:start + batch_size]).to(device)
            outputs.append(encoder(batch).cpu().numpy())
    return np.concatenate(outputs, axis=0)


def sample_n_per_class(y_train: np.ndarray, n: int,
                       rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Return exactly N support indices per class and all remaining train indices."""
    support, unlabeled = [], []
    for cls in np.unique(y_train):
        class_ids = np.flatnonzero(y_train == cls)
        if len(class_ids) <= n:
            raise ValueError(
                f"Class {cls!r} has {len(class_ids)} training windows; "
                f"N={n} requires at least {n + 1} so an unlabelled example remains."
            )
        chosen = rng.permutation(class_ids)
        support.extend(chosen[:n].tolist())
        unlabeled.extend(chosen[n:].tolist())
    return (np.asarray(support, dtype=np.int64),
            np.asarray(unlabeled, dtype=np.int64))


def evaluate_frozen_embeddings(z_support: np.ndarray, y_support: np.ndarray,
                               z_test: np.ndarray, y_test: np.ndarray,
                               cfg: dict) -> dict:
    """Evaluate cosine KNN and a logistic-regression linear probe."""
    n_classes = len(np.unique(y_support))
    k = min(int(cfg.get("knn_k", 5)), len(y_support))
    knn = KNeighborsClassifier(n_neighbors=max(1, k), metric="cosine")
    knn.fit(z_support, y_support)

    linear_probe = LogisticRegression(
        max_iter=int(cfg.get("linear_probe_max_iter", 1000)),
        solver="lbfgs",
        random_state=int(cfg.get("linear_probe_seed", 42)),
    )
    linear_probe.fit(z_support, y_support)

    output = {}
    for name, model in (("knn_cosine", knn), ("linear_probe", linear_probe)):
        prediction = model.predict(z_test)
        output[name] = {
            "accuracy": float(accuracy_score(y_test, prediction)),
            "macro_f1": float(f1_score(y_test, prediction, average="macro",
                                        labels=np.unique(y_test), zero_division=0)),
        }
    return output


def run_experiment(X: np.ndarray, y: np.ndarray, subjects: np.ndarray,
                   dataset: str, cfg: dict) -> pd.DataFrame:
    n_splits = int(cfg.get("n_folds", 5))
    n_values = [int(v) for v in cfg.get("n_shots", [1, 5, 10, 50])]
    draws = int(cfg.get("n_draws", 5))
    seeds = [int(v) for v in cfg.get("seeds", [42, 123, 2026])]
    if n_splits != 5:
        raise ValueError("This protocol requires exactly 5 subject-grouped folds.")
    if draws != 5:
        raise ValueError("This protocol requires exactly 5 support-set draws.")
    if len(seeds) != 3:
        raise ValueError("This protocol requires exactly 3 seeds.")
    if sorted(n_values) != [1, 5, 10, 50]:
        raise ValueError("n_shots must contain exactly [1, 5, 10, 50].")

    unique_subjects = np.unique(subjects)
    if len(unique_subjects) < n_splits:
        raise ValueError(f"5-fold CV requires at least 5 subjects; found {len(unique_subjects)}.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_records = []
    splitter = GroupKFold(n_splits=n_splits)
    indices = np.arange(len(X))

    # Use a stable label vocabulary for consistent class IDs across folds.
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y.astype(str))

    for seed in seeds:
        phase0.seed_all(seed)
        print(f"\n===== {dataset.upper()} | seed={seed} =====")
        for fold, (train_idx, test_idx) in enumerate(
                splitter.split(indices, y_encoded, groups=subjects), start=1):
            train_subjects = set(subjects[train_idx].tolist())
            test_subjects = set(subjects[test_idx].tolist())
            if not train_subjects.isdisjoint(test_subjects):
                raise RuntimeError("Subject leakage detected between train and test folds.")

            X_train_raw, X_test_raw = X[train_idx], X[test_idx]
            y_train, y_test = y_encoded[train_idx], y_encoded[test_idx]
            # Fit normalization only on the training subjects in this fold.
            X_train, X_test, _, _ = phase0.normalize_train_only(X_train_raw, X_test_raw)

            train_classes = np.unique(y_train)
            valid_test = np.isin(y_test, train_classes)
            if not valid_test.all():
                absent = label_encoder.inverse_transform(np.unique(y_test[~valid_test]))
                print(f"[WARN] Fold {fold}: ignoring test-only classes absent from training: {absent.tolist()}")
            X_test, y_test = X_test[valid_test], y_test[valid_test]
            if len(X_test) == 0:
                raise ValueError(f"Fold {fold} has no test windows for classes represented in training.")

            print(f"Fold {fold}/5 | train subjects={len(train_subjects)} "
                  f"test subjects={len(test_subjects)} | train windows={len(X_train)} "
                  f"test windows={len(X_test)}")

            for n_shots in n_values:
                for draw in range(1, draws + 1):
                    draw_seed = seed * 1_000_000 + fold * 10_000 + n_shots * 100 + draw
                    rng = np.random.default_rng(draw_seed)
                    support_idx, unlabeled_idx = sample_n_per_class(y_train, n_shots, rng)

                    # SSL sees only the unlabelled remainder of training subjects.
                    X_unlabeled = torch.from_numpy(X_train[unlabeled_idx])
                    phase0.seed_all(draw_seed)
                    encoder = phase0.pretrain_masked(X_unlabeled, cfg, device)
                    encoder.eval()
                    for parameter in encoder.parameters():
                        parameter.requires_grad_(False)

                    z_support = extract_embeddings(encoder, X_train[support_idx], device)
                    z_test = extract_embeddings(encoder, X_test, device)
                    metrics = evaluate_frozen_embeddings(
                        z_support, y_train[support_idx], z_test, y_test, cfg
                    )

                    for classifier, values in metrics.items():
                        all_records.append({
                            "dataset": dataset,
                            "seed": seed,
                            "fold": fold,
                            "n_shots": n_shots,
                            "draw": draw,
                            "classifier": classifier,
                            "accuracy": values["accuracy"],
                            "macro_f1": values["macro_f1"],
                            "support_windows": len(support_idx),
                            "unlabeled_windows": len(unlabeled_idx),
                            "test_windows": len(X_test),
                            "train_subjects": len(train_subjects),
                            "test_subjects": len(test_subjects),
                        })
                    del encoder
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

    return pd.DataFrame(all_records)


def summarize_results(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    # First average the five folds and five draws within each seed.
    per_seed = (raw.groupby(["dataset", "seed", "n_shots", "classifier"], as_index=False)
                .agg(accuracy=("accuracy", "mean"), macro_f1=("macro_f1", "mean")))
    # Final mean +/- sample standard deviation over the three seed-level scores.
    summary = (per_seed.groupby(["dataset", "n_shots", "classifier"], as_index=False)
               .agg(accuracy_mean=("accuracy", "mean"),
                    accuracy_std=("accuracy", "std"),
                    macro_f1_mean=("macro_f1", "mean"),
                    macro_f1_std=("macro_f1", "std")))
    return per_seed, summary


def run(config_path: str | Path) -> None:
    config_path = Path(config_path).resolve()
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    dataset = cfg["dataset"].lower()
    print(f"\nLoading {dataset.upper()} using {config_path}")

    records = phase0.LOADERS[dataset](cfg)
    X, y, subjects = phase0.make_windows(
        records,
        float(cfg["sampling_rate_hz"]),
        float(cfg.get("window_seconds", 2.56)),
        float(cfg.get("overlap", 0.5)),
    )
    print(f"Segments={len(records):,} | windows={len(X):,} | shape={X.shape} "
          f"| subjects={len(np.unique(subjects))}")

    raw = run_experiment(X, y, subjects, dataset, cfg)
    # Config output_dir is relative to Phase 0's helper path convention.
    output_dir = phase0.path_of(cfg.get("output_dir", "../../outputs/phase1")) / dataset
    output_dir.mkdir(parents=True, exist_ok=True)
    per_seed, summary = summarize_results(raw)
    raw.to_csv(output_dir / "runs.csv", index=False)
    per_seed.to_csv(output_dir / "seed_results.csv", index=False)
    summary.to_csv(output_dir / "summary.csv", index=False)
    (output_dir / "summary.json").write_text(
        summary.to_json(orient="records", indent=2), encoding="utf-8"
    )

    print("\n===== PHASE 1 SUMMARY (mean +/- std across 3 seeds) =====")
    for row in summary.itertuples(index=False):
        print(f"N={row.n_shots:>2} | {row.classifier:<14} | "
              f"Accuracy={row.accuracy_mean:.4f} +/- {row.accuracy_std:.4f} | "
              f"Macro-F1={row.macro_f1_mean:.4f} +/- {row.macro_f1_std:.4f}")
    print(f"\nSaved Phase 1 results to: {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 1: subject-grouped few-shot evaluation")
    parser.add_argument("--config", required=True, help="Path to a Phase 1 dataset JSON config")
    args = parser.parse_args()
    run(args.config)
