from __future__ import annotations

import argparse
import importlib.util
import json
import hashlib
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PHASE2_DIR = ROOT / "phases" / "phase2"
PHASE3_DIR = ROOT / "phases" / "phase3"
PHASE4_DIR = ROOT / "phases" / "phase4"
PHASE0_DIR = ROOT / "phases" / "phase0"
CACHE_DIR = ROOT / "outputs" / "_cache"
DATASETS = ["motionsense", "pamap2", "uschad", "wisdm"]
DEFAULT_SEEDS = [42, 123, 456]
DEFAULT_FOLDS = 5


def load_phase0_module():
    """Load the existing Phase 0 preprocessing implementation."""
    phase0_path = PHASE0_DIR / "har_pipeline_phase0.py"

    if not phase0_path.exists():
        raise FileNotFoundError(
            f"Phase 0 pipeline not found: {phase0_path}"
        )

    spec = importlib.util.spec_from_file_location(
        "phase0_cache_builder",
        phase0_path
    )

    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load Phase 0 from {phase0_path}")

    phase0 = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = phase0
    spec.loader.exec_module(phase0)

    return phase0


def validate_cache(cache_file, expected_window_size):
    """Check that an existing cache has the required arrays and shape."""
    with np.load(cache_file, allow_pickle=False) as pack:
        required = {"X", "y", "subjects"}

        if not required.issubset(pack.files):
            raise ValueError(
                f"Invalid cache {cache_file}: "
                f"missing {required - set(pack.files)}"
            )

        X = pack["X"]
        y = pack["y"]
        subjects = pack["subjects"]

        if X.ndim != 3:
            raise ValueError(
                f"Invalid cache {cache_file}: expected 3D X, got {X.shape}"
            )

        if X.shape[1] != expected_window_size:
            raise ValueError(
                f"Invalid cache {cache_file}: expected "
                f"{expected_window_size} samples per window, "
                f"got {X.shape[1]}"
            )

        if len(X) != len(y) or len(X) != len(subjects):
            raise ValueError(
                f"Invalid cache {cache_file}: "
                "X, y and subjects have inconsistent lengths."
            )


def ensure_preprocessing_caches(datasets):
    """Create missing dataset caches using the original Phase 0 configs."""
    phase0 = load_phase0_module()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    print("\n========== PREPROCESSING CACHE CHECK ==========")

    for dataset in datasets:
        config_path = PHASE0_DIR / "configs" / f"{dataset}.json"

        if not config_path.exists():
            raise FileNotFoundError(
                f"Original Phase 0 config not found: {config_path}"
            )

        cfg = json.loads(config_path.read_text(encoding="utf-8"))

        if cfg["dataset"].lower() != dataset:
            raise ValueError(
                f"Dataset mismatch in {config_path}: "
                f"expected {dataset}, got {cfg['dataset']}"
            )

        if dataset not in phase0.LOADERS:
            raise KeyError(
                f"No Phase 0 loader registered for {dataset}"
            )

        rate = float(cfg["sampling_rate_hz"])
        seconds = float(cfg.get("window_seconds", 2.56))
        overlap = float(cfg.get("overlap", 0.5))

        window_size = int(round(rate * seconds))
        overlap_percent = int(round(overlap * 100))
        rate_tag = f"{rate:g}"

        cache_file = CACHE_DIR / (
            f"{dataset}_r{rate_tag}_w{window_size}_o{overlap_percent}.npz"
        )

        existing = sorted(
            CACHE_DIR.glob(f"{dataset}_r*_w*_o*.npz")
        )

        # Archive outdated caches instead of deleting them.
        unexpected = [
            path for path in existing if path != cache_file
        ]

        
        if unexpected:
            archive_dir = CACHE_DIR / "archive"
            archive_dir.mkdir(parents=True, exist_ok=True)

            for old_cache in unexpected:
                destination = archive_dir / old_cache.name

                # Avoid overwriting an existing archived cache.
                if destination.exists():
                    import time
                    timestamp = time.strftime("%Y%m%d_%H%M%S")
                    destination = archive_dir / (
                        f"{old_cache.stem}_{timestamp}{old_cache.suffix}"
                    )

                old_cache.rename(destination)

                print(
                    f"[CACHE ARCHIVED] {old_cache.name} "
                    f"-> archive/{destination.name}"
                )

        if cache_file.exists():
            validate_cache(cache_file, window_size)
            print(f"[CACHE REUSED] {dataset}: {cache_file.name}")
            continue

        print(f"\n[CACHE BUILD] {dataset.upper()}")
        print(f"Config: {config_path.name}")
        print(
            f"Sampling rate={rate:g} Hz | "
            f"Window={seconds:g} seconds | "
            f"Overlap={overlap * 100:g}% | "
            f"Samples per window={window_size}"
        )

        records = phase0.LOADERS[dataset](cfg)

        X, y, subjects = phase0.make_windows(
            records,
            rate,
            seconds,
            overlap
        )

        if X.shape[1] != window_size:
            raise ValueError(
                f"Unexpected window size for {dataset}: "
                f"expected {window_size}, got {X.shape[1]}"
            )

        np.savez_compressed(
            cache_file,
            X=X,
            y=y,
            subjects=subjects
        )

        validate_cache(cache_file, window_size)

        print(
            f"[CACHE SAVED] {cache_file.name} | "
            f"Windows={len(X):,} | Shape={X.shape}"
        )

    print("\n========== CACHE CHECK COMPLETE ==========")


# Phase 2's old span_masked_ssl is deliberately excluded. The final method
# with this name is the improved Phase 3 implementation.
PHASE2_METHODS = [
    "simclr",
    "ts_tcc",
    "masked_reconstruction",
    "contrastive_ssl",
    "predictive_ssl",
    "random_encoder_knn",
    "supervised_cnn_fewshot",
    "handcrafted_rf",
    "supervised_cnn_100pct",
]
FINAL_METHODS = [
    "simclr",
    "ts_tcc",
    "masked_reconstruction",
    "span_masked_ssl",
    "contrastive_ssl",
    "predictive_ssl",
    "random_encoder_knn",
    "supervised_cnn_fewshot",
    "handcrafted_rf",
    "supervised_cnn_100pct",
]
CANONICAL_MASK_RATIO = 0.25
CANONICAL_SPAN_LENGTH = 16
DEFAULT_LABEL_FRACTIONS = [0.01, 0.05, 0.10, 0.20, 0.50]


def load_phase2_without_touching_source():
    """Load Phase 2 as-is, with a runtime-only workaround for its duplicate del.

    The uploaded Phase 2 runner deletes encoder/clf inside the SSL branch and
    then deletes them a second time after both branches. The second deletion
    raises UnboundLocalError for SSL and baseline runs. Remove only that
    duplicate line from the in-memory source; no Phase 2 file is changed.
    """
    source_path = PHASE2_DIR / "run_phase2.py"
    lines = source_path.read_text(encoding="utf-8").splitlines()
    positions = [i for i, line in enumerate(lines) if line.strip() == "del encoder,clf"]
    if len(positions) != 2:
        raise RuntimeError(
            "Phase 2 source differs from the inspected project snapshot: "
            "expected exactly two `del encoder,clf` lines. No files were modified."
        )
    del lines[positions[-1]]
    source = "\n".join(lines) + "\n"

    if str(PHASE2_DIR) not in sys.path:
        sys.path.insert(0, str(PHASE2_DIR))
    module = types.ModuleType("run_phase2")
    module.__file__ = str(source_path)
    module.__package__ = ""
    sys.modules["run_phase2"] = module
    exec(compile(source, str(source_path), "exec"), module.__dict__)
    return module


def load_phase3_and_phase4(phase2_module):
    for directory in (str(PHASE2_DIR), str(PHASE3_DIR), str(PHASE4_DIR)):
        if directory not in sys.path:
            sys.path.insert(0, directory)
    # Phase 3 and Phase 4 import the existing run_phase2 module. Ensure both
    # reuse the exact module loaded above, rather than a second copy.
    sys.modules["run_phase2"] = phase2_module

    def load_module(name: str, path: Path):
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module

    phase3 = load_module("phase3_runner_for_phase5", PHASE3_DIR / "run_phase3.py")
    phase4 = load_module("phase4_runner_for_phase5", PHASE4_DIR / "run_phase4.py")
    return phase3, phase4


def read_config(phase_dir: Path, dataset: str, override: Path | None) -> dict:
    path = override if override else phase_dir / "configs" / f"{dataset}.json"
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    cfg = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return cfg


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def add_run_metadata(frame: pd.DataFrame, phase: str) -> pd.DataFrame:
    if frame.empty:
        return frame
    frame = frame.copy()
    frame["phase"] = phase
    for col in ("seed", "fold"):
        if col not in frame.columns:
            frame[col] = np.nan
    config_columns = [
        c for c in ("mask_ratio", "span_length", "split_strategy", "label_fraction")
        if c in frame.columns
    ]

    def config_string(row):
        values = [f"{col}={row[col]}" for col in config_columns if pd.notna(row.get(col))]
        return ";".join(values) if values else "original_phase_config"

    frame["config_key"] = frame.apply(config_string, axis=1)
    if "config" not in frame.columns:
        frame["config"] = "{}"
    frame["config"] = frame["config"].fillna("{}")
    frame["config_hash"] = frame["config"].astype(str).map(
        lambda value: hashlib.sha256(value.encode("utf-8")).hexdigest()[:12]
    )
    identity = ["phase", "dataset", "method", "seed", "fold", "config_key", "config_hash"]
    frame["run_id"] = frame[identity].astype(str).agg("|".join, axis=1)
    return frame


def collect_run_log(output_roots: dict[str, Path], report_dir: Path, datasets: list[str], config_override: Path | None = None) -> pd.DataFrame:
    frames = []
    for dataset in datasets:
        for phase in ("phase2", "phase3", "phase4"):
            df = read_csv(output_roots[phase] / dataset / "runs.csv")
            if df.empty:
                continue
            if phase == "phase2":
                # Discard the obsolete Phase 2 span-masking result, if a prior
                # run left it in the append-only CSV.
                df = df[df.method != "span_masked_ssl"]
            phase_dir = {"phase2": PHASE2_DIR, "phase3": PHASE3_DIR, "phase4": PHASE4_DIR}[phase]
            cfg_path = config_override if config_override else phase_dir / "configs" / f"{dataset}.json"
            if cfg_path.exists():
                df["config"] = json.dumps(json.loads(cfg_path.read_text(encoding="utf-8")), sort_keys=True)
            frames.append(add_run_metadata(df, phase))

    label_path = report_dir / "label_efficiency_runs.csv"
    label_df = read_csv(label_path)
    if not label_df.empty:
        frames.append(add_run_metadata(label_df, "label_efficiency"))

    if not frames:
        raise FileNotFoundError(
            "No Phase 2/3/4 experiment logs were found. Phase 5 must finish "
            "the experiment runs before report consolidation."
        )

    log = pd.concat(frames, ignore_index=True, sort=False)
    log = log.drop_duplicates(subset=["run_id"], keep="last")
    preferred = [
        "run_id", "phase", "dataset", "method", "config", "config_key", "config_hash", "seed", "fold",
        "split_strategy", "mask_ratio", "span_length", "label_fraction",
        "few_shot_windows", "labelled_windows", "train_windows", "test_windows",
        "accuracy", "macro_f1", "pretrain_seconds", "probe_seconds", "checkpoint",
    ]
    columns = [c for c in preferred if c in log.columns]
    columns += [c for c in log.columns if c not in columns]
    report_dir.mkdir(parents=True, exist_ok=True)
    log[columns].to_csv(report_dir / "all_runs.csv", index=False)
    return log


def build_main_table(log: pd.DataFrame, report_dir: Path, datasets: list[str]) -> pd.DataFrame:
    rows = []
    for dataset in datasets:
        ds = log[log.dataset == dataset]
        phase2 = ds[(ds.phase == "phase2") & ds.method.isin(PHASE2_METHODS)]
        ratios = pd.to_numeric(ds["mask_ratio"], errors="coerce") if "mask_ratio" in ds else pd.Series(np.nan, index=ds.index)
        spans = pd.to_numeric(ds["span_length"], errors="coerce") if "span_length" in ds else pd.Series(np.nan, index=ds.index)
        phase3 = ds[
            (ds.phase == "phase3")
            & (ds.method == "span_masked_ssl")
            & np.isclose(ratios, CANONICAL_MASK_RATIO)
            & (spans == CANONICAL_SPAN_LENGTH)
        ]
        for method in FINAL_METHODS:
            source = phase3 if method == "span_masked_ssl" else phase2[phase2.method == method]
            if source.empty:
                rows.append({
                    "dataset": dataset, "method": method,
                    "macro_f1_mean": np.nan, "macro_f1_std": np.nan,
                    "runs": 0, "source": "MISSING",
                })
                continue
            values = pd.to_numeric(source.macro_f1, errors="coerce").dropna()
            rows.append({
                "dataset": dataset,
                "method": method,
                "macro_f1_mean": values.mean(),
                "macro_f1_std": values.std(ddof=1) if len(values) > 1 else 0.0,
                "runs": int(values.count()),
                "source": "phase3_improved_span_masked_ssl" if method == "span_masked_ssl" else "phase2",
            })

    table = pd.DataFrame(rows)
    table["macro_f1_mean_std"] = table.apply(
        lambda row: "—" if pd.isna(row.macro_f1_mean) else
        f"{row.macro_f1_mean:.4f} ± {0.0 if pd.isna(row.macro_f1_std) else row.macro_f1_std:.4f}",
        axis=1,
    )
    table.to_csv(report_dir / "main_table_long.csv", index=False)
    table.pivot(index="method", columns="dataset", values="macro_f1_mean_std") \
        .reindex(FINAL_METHODS).to_csv(report_dir / "main_table_macro_f1.csv")
    return table


def build_leakage_table(output_roots: dict[str, Path], report_dir: Path, datasets: list[str]) -> pd.DataFrame:
    frames = []
    for dataset in datasets:
        frame = read_csv(output_roots["phase4"] / dataset / "leakage_gap.csv")
        if frame.empty:
            continue
        if "dataset" not in frame.columns:
            frame.insert(0, "dataset", dataset)
        frames.append(frame)
    if not frames:
        result = pd.DataFrame()
    else:
        result = pd.concat(frames, ignore_index=True, sort=False)
    result.to_csv(report_dir / "leakage_gap_table.csv", index=False)
    return result


def build_mask_ablation(log: pd.DataFrame, report_dir: Path) -> pd.DataFrame:
    frame = log[(log.phase == "phase3") & (log.method == "span_masked_ssl")].copy()
    if frame.empty:
        result = pd.DataFrame(columns=["mask_ratio", "span_length", "macro_f1_mean", "macro_f1_std", "runs"])
    else:
        frame["mask_ratio"] = pd.to_numeric(frame.mask_ratio, errors="coerce")
        frame["span_length"] = pd.to_numeric(frame.span_length, errors="coerce")
        frame["macro_f1"] = pd.to_numeric(frame.macro_f1, errors="coerce")
        group_columns = (["dataset"] if "dataset" in frame.columns else []) + ["mask_ratio", "span_length"]
        result = frame.groupby(group_columns, as_index=False).agg(
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", "std"),
            runs=("macro_f1", "count"),
        )
    result.to_csv(report_dir / "mask_ratio_ablation.csv", index=False)
    if not result.empty:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 5))
        grouping = ["dataset", "span_length"] if "dataset" in result.columns else ["span_length"]
        for keys, group in result.groupby(grouping):
            group = group.sort_values("mask_ratio")
            if isinstance(keys, tuple) and len(keys) == 2:
                dataset_name, span = keys
                label = f"{dataset_name} | span {int(span)}"
            else:
                span = keys[-1] if isinstance(keys, tuple) else keys
                label = f"Span length {int(span)}"
            ax.errorbar(
                group.mask_ratio, group.macro_f1_mean,
                yerr=group.macro_f1_std.fillna(0), marker="o", capsize=4,
                label=label,
            )
        ax.set_xlabel("Mask ratio")
        ax.set_ylabel("Macro-F1")
        ax.set_title("Improved span-masked SSL: mask-ratio ablation")
        ax.grid(True, alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(report_dir / "mask_ratio_ablation.png", dpi=220)
        plt.close(fig)
    return result


def build_label_efficiency(report_dir: Path) -> pd.DataFrame:
    frame = read_csv(report_dir / "label_efficiency_runs.csv")
    if frame.empty:
        result = pd.DataFrame()
        result.to_csv(report_dir / "label_efficiency.csv", index=False)
        return result
    if "labelled_windows" not in frame.columns and "few_shot_windows" in frame.columns:
        frame["labelled_windows"] = frame["few_shot_windows"]
    frame["labelled_windows"] = pd.to_numeric(frame.labelled_windows, errors="coerce")
    frame["macro_f1"] = pd.to_numeric(frame.macro_f1, errors="coerce")
    
    keys = [
        "dataset",
        "method",
        "label_fraction",
    ]

    # Keep different masking configurations separate where applicable.
    for col in ("mask_ratio", "span_length"):
        if col in frame.columns:
            if frame[col].notna().any():
                keys.append(col)

    result = frame.groupby(keys, as_index=False, dropna=False).agg(
        labelled_windows=("labelled_windows", "mean"),
        macro_f1_mean=("macro_f1", "mean"),
        macro_f1_std=("macro_f1", "std"),
        runs=("macro_f1", "count"),
    )

    result.to_csv(report_dir / "label_efficiency.csv", index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for dataset, ds in result.groupby("dataset"):
        fig, ax = plt.subplots(figsize=(9, 5.5))
        for method, group in ds.groupby("method"):
            group = group.sort_values("labelled_windows")
            ax.plot(group.labelled_windows, group.macro_f1_mean, marker="o", label=method)
        ax.set_xlabel("Number of labelled training windows (N)")
        ax.set_ylabel("Macro-F1")
        ax.set_title(f"Label efficiency — {dataset}")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=7, bbox_to_anchor=(1.02, 1), loc="upper left")
        fig.tight_layout()
        fig.savefig(report_dir / f"label_efficiency_{dataset}.png", dpi=220)
        plt.close(fig)
    return result


def export_uschad_diagnostics(phase2, phase3, phase2_root: Path, phase3_root: Path, report_dir: Path,
                              seeds: list[int], folds: int, cfg: dict, max_windows_per_fold: int = 500):
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.manifold import TSNE
    from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.preprocessing import LabelEncoder
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dataset = "uschad"
    pack = np.load(phase2.cache_path(dataset))
    X = pack["X"].astype(np.float32)
    y = pack["y"].astype(str)
    subjects = pack["subjects"].astype(str)
    p2_path = phase2_root / dataset / "runs.csv"
    p3_path = phase3_root / dataset / "runs.csv"
    p2_runs, p3_runs = read_csv(p2_path), read_csv(p3_path)
    p2_runs = p2_runs[p2_runs.method == "random_encoder_knn"]
    p3_runs = p3_runs[
        (p3_runs.method == "span_masked_ssl")
        & np.isclose(pd.to_numeric(p3_runs.mask_ratio, errors="coerce"), CANONICAL_MASK_RATIO)
        & (pd.to_numeric(p3_runs.span_length, errors="coerce") == CANONICAL_SPAN_LENGTH)
    ]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    prediction_rows, embedding_rows = [], []
    from ssl_methods import HAREncoder

    def load_checkpoint(path):
        return torch.load(path, map_location="cpu", weights_only=False)

    for seed in seeds:
        phase2.seed_all(seed)
        heldout = phase2.subject_folds(subjects, folds, seed)
        for fold, test_subjects in enumerate(heldout):
            p2row = p2_runs[(p2_runs.seed == seed) & (p2_runs.fold == fold)]
            p3row = p3_runs[(p3_runs.seed == seed) & (p3_runs.fold == fold)]
            if p2row.empty or p3row.empty:
                print(f"[WARN] USC-HAD diagnostic checkpoint missing for seed={seed}, fold={fold}; skipped.")
                continue
            train_mask = ~np.isin(subjects, list(test_subjects))
            test_mask = ~train_mask
            X_train, X_test = X[train_mask], X[test_mask]
            y_train, y_test = y[train_mask], y[test_mask]
            X_train, X_test, _, _ = phase2.normalize(X_train, X_test)
            label_encoder = LabelEncoder()
            y_train_encoded = label_encoder.fit_transform(y_train)
            keep = np.isin(y_test, label_encoder.classes_)
            X_test, y_test = X_test[keep], y_test[keep]
            y_test_encoded = label_encoder.transform(y_test)
            support = phase2.fewshot_indices(
                y_train_encoded, float(cfg.get("few_shot_fraction", 0.1)), seed + fold
            )
            p2_checkpoint = ROOT / str(p2row.iloc[-1].checkpoint)
            p3_checkpoint = ROOT / str(p3row.iloc[-1].checkpoint)
            if not p2_checkpoint.exists() or not p3_checkpoint.exists():
                print(f"[WARN] USC-HAD checkpoint file missing for seed={seed}, fold={fold}; skipped.")
                continue
            random_state = load_checkpoint(p2_checkpoint)
            masked_state = load_checkpoint(p3_checkpoint)
            channels = X.shape[-1]
            hidden = int(cfg.get("hidden_dim", 128))
            embed_dim = int(cfg.get("embed_dim", 64))
            random_encoder = HAREncoder(channels, hidden, embed_dim).to(device)
            random_encoder.load_state_dict(random_state["encoder_state_dict"])
            masked_encoder = HAREncoder(channels, hidden, embed_dim).to(device)
            masked_encoder.load_state_dict(masked_state["encoder_state_dict"])

            random_support = phase2.encode(random_encoder, X_train[support], device)
            random_test = phase2.encode(random_encoder, X_test, device)
            knn = KNeighborsClassifier(
                n_neighbors=max(1, min(int(cfg.get("knn_k", 5)), len(support))),
                metric="cosine", weights="distance",
            )
            knn.fit(random_support, y_train_encoded[support])
            _random_predictions = knn.predict(random_test)

            masked_support = phase2.encode(masked_encoder, X_train[support], device)
            masked_test = phase2.encode(masked_encoder, X_test, device)
            probe = LogisticRegression(
                max_iter=int(cfg.get("probe_max_iter", 1000)),
                class_weight="balanced", C=float(cfg.get("probe_C", 1.0)),
                random_state=seed,
            )
            probe.fit(masked_support, y_train_encoded[support])
            masked_predictions = probe.predict(masked_test)
            prediction_rows.extend(
                {"y_true": truth, "y_pred": prediction, "seed": seed, "fold": fold}
                for truth, prediction in zip(
                    label_encoder.inverse_transform(y_test_encoded),
                    label_encoder.inverse_transform(masked_predictions),
                )
            )

            rng = np.random.default_rng(seed * 1000 + fold)
            selected = np.arange(len(X_test))
            if len(selected) > max_windows_per_fold:
                selected = np.sort(rng.choice(selected, max_windows_per_fold, replace=False))
            labels = label_encoder.inverse_transform(y_test_encoded[selected])
            for method, embeddings in (("random_encoder", random_test[selected]), ("span_masked_ssl", masked_test[selected])):
                for label, vector in zip(labels, embeddings):
                    row = {"method": method, "label": label, "seed": seed, "fold": fold}
                    row.update({f"embedding_{i}": float(value) for i, value in enumerate(vector)})
                    embedding_rows.append(row)
            print(f"USC-HAD diagnostics: seed={seed}, fold={fold}, sampled={len(selected)}")
            del random_encoder, masked_encoder, knn, probe
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    diagnostics_dir = report_dir / "diagnostics"
    diagnostics_dir.mkdir(parents=True, exist_ok=True)
    if not prediction_rows or not embedding_rows:
        raise RuntimeError(
            "USC-HAD diagnostics could not be generated. Check that the main "
            "Phase 2 random_encoder_knn and Phase 3 ratio=0.25/span=16 runs completed."
        )
    predictions = pd.DataFrame(prediction_rows)
    embeddings = pd.DataFrame(embedding_rows)
    predictions.to_csv(diagnostics_dir / "uschad_predictions.csv", index=False)
    embeddings.to_csv(diagnostics_dir / "encoder_embeddings.csv", index=False)

    labels = sorted(set(predictions.y_true.astype(str)) | set(predictions.y_pred.astype(str)))
    matrix = confusion_matrix(predictions.y_true.astype(str), predictions.y_pred.astype(str), labels=labels)
    fig, ax = plt.subplots(figsize=(9, 8))
    ConfusionMatrixDisplay(matrix, display_labels=labels).plot(ax=ax, xticks_rotation=45, colorbar=False)
    ax.set_title("USC-HAD — out-of-fold confusion matrix (improved span-masked encoder)")
    fig.tight_layout()
    fig.savefig(report_dir / "uschad_confusion_matrix.png", dpi=220)
    plt.close(fig)

    embedding_columns = [column for column in embeddings.columns if column.startswith("embedding_")]
    tsne_values = embeddings[embedding_columns].to_numpy()
    if len(tsne_values) < 4:
        raise RuntimeError("Not enough USC-HAD embeddings for a t-SNE plot (need at least 4).")
    perplexity = min(30, max(2, (len(tsne_values) - 1) // 3))
    coordinates = TSNE(
        n_components=2, random_state=42, init="pca", learning_rate="auto",
        perplexity=perplexity,
    ).fit_transform(tsne_values)
    embeddings["tsne_1"], embeddings["tsne_2"] = coordinates[:, 0], coordinates[:, 1]
    fig, ax = plt.subplots(figsize=(8, 6))
    for method, group in embeddings.groupby("method"):
        ax.scatter(group.tsne_1, group.tsne_2, s=10, alpha=0.65, label=method)
    ax.set_title("USC-HAD embeddings: random vs improved span-masked encoder")
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.legend()
    fig.tight_layout()
    fig.savefig(report_dir / "uschad_tsne_random_vs_masked.png", dpi=220)
    plt.close(fig)
    embeddings.to_csv(diagnostics_dir / "encoder_embeddings_with_tsne.csv", index=False)


def write_excel(report_dir: Path, log: pd.DataFrame, main_table: pd.DataFrame,
                leakage: pd.DataFrame, label_efficiency: pd.DataFrame, ablation: pd.DataFrame):
    path = report_dir / "phase5_results.xlsx"
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        log.to_excel(writer, sheet_name="Run Log", index=False)
        main_table.to_excel(writer, sheet_name="Main Comparison", index=False)
        label_efficiency.to_excel(writer, sheet_name="Label Efficiency", index=False)
        leakage.to_excel(writer, sheet_name="Leakage Gap", index=False)
        ablation.to_excel(writer, sheet_name="Mask Ablation", index=False)
    return path


def write_report(report_dir: Path, main_table: pd.DataFrame, leakage: pd.DataFrame,
                 label_efficiency: pd.DataFrame, ablation: pd.DataFrame, excel_path: Path,
                 datasets: list[str], seeds: list[int], folds: int, label_fractions: list[float]):
    lines = [
        "# HAR Project — Phase 5 Results Report",
        "",
        "## Experiment execution",
        f"- Datasets: {', '.join(datasets)}",
        f"- Seeds: {seeds}",
        f"- Subject-wise folds: {folds}",
        f"- Label-budget fractions: {label_fractions}",
        "- The original Phase 0–4 configuration files were read without modification.",
        "- The final `span_masked_ssl` comparison uses the improved Phase 3 implementation; the obsolete Phase 2 version is excluded.",
        "",
        "## Main comparison coverage",
        f"- Expected rows: {len(datasets) * len(FINAL_METHODS)}",
        f"- Present rows: {int((main_table.runs > 0).sum()) if not main_table.empty else 0}",
        "",
        "## Generated deliverables",
        f"- Main comparison: `main_table_macro_f1.csv`",
        f"- Complete run log: `all_runs.csv`",
        f"- Label-efficiency results: `label_efficiency.csv`",
        f"- Leakage-gap table: `leakage_gap_table.csv` (rows: {len(leakage)})",
        f"- Mask-ratio ablation: `mask_ratio_ablation.csv` and `mask_ratio_ablation.png` (rows: {len(ablation)})",
        (
            "- USC-HAD confusion matrix: `uschad_confusion_matrix.png`"
            if "uschad" in datasets
            else "- USC-HAD confusion matrix: skipped (USC-HAD not selected)."
        ),
        (
            "- USC-HAD t-SNE comparison: `uschad_tsne_random_vs_masked.png`"
            if "uschad" in datasets
            else "- USC-HAD t-SNE comparison: skipped (USC-HAD not selected)."
        ),
        f"- Consolidated workbook: `{excel_path.name}`",
        "",
        "## Notes",
        "- Macro-F1 standard deviations in the main table are calculated across the recorded seed/fold runs.",
        "- The main table uses Phase 3 mask ratio 0.25 and span length 16 for the improved span-masked method, matching the canonical Phase 2 config values.",
        "- Label-efficiency runs vary only `few_shot_fraction` in an in-memory copy of the original config. All other hyperparameters remain unchanged.",
        "- A missing method/dataset combination is marked as missing in the main table rather than being filled with an invented value.",
        "",
    ]
    (report_dir / "results_report.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(
        description="Run selected HAR experiments and generate only their corresponding results."
    )
    parser.add_argument("--dataset", nargs="+", choices=DATASETS, default=DATASETS,
                        help="Datasets to run (default: all four).")
    parser.add_argument("--seeds", nargs="+", type=int,
                        help="Optional explicit seed override; otherwise original defaults are used.")
    parser.add_argument("--folds", type=int,
                        help="Optional explicit fold override; otherwise original defaults are used.")
    parser.add_argument("--config", type=Path,
                        help="Optional external quick-test JSON; original phase configs remain untouched.")
    parser.add_argument("--label-fractions", nargs="+", type=float,
                        help="Label-budget fractions for label-efficiency.")
    parser.add_argument(
        "--experiment",
        choices=["all", "comparison", "ablation", "label_efficiency", "leakage"],
        default="all",
        help="Experiment to execute (default: all).",
    )
    parser.add_argument("--plan-only", action="store_true",
                        help="Print the execution plan without training models.")
    args = parser.parse_args()

    datasets = list(args.dataset)
    experiment = args.experiment
    if args.config and not args.config.exists():
        parser.error(f"Config file does not exist: {args.config}")

    # Load runners once. Phase 2 is also a shared dependency of Phase 3/4.
    phase2 = load_phase2_without_touching_source()
    phase3, phase4 = load_phase3_and_phase4(phase2)

    seeds = list(args.seeds) if args.seeds else list(DEFAULT_SEEDS)
    folds = int(args.folds) if args.folds is not None else DEFAULT_FOLDS
    if args.config:
        quick_cfg = json.loads(args.config.read_text(encoding="utf-8"))
        seeds = list(args.seeds) if args.seeds else list(quick_cfg.get("seeds", seeds))
        folds = int(args.folds) if args.folds is not None else int(quick_cfg.get("folds", folds))
        label_fractions = list(args.label_fractions) if args.label_fractions else list(
            quick_cfg.get("label_fractions", DEFAULT_LABEL_FRACTIONS)
        )
    else:
        label_fractions = list(args.label_fractions) if args.label_fractions else list(DEFAULT_LABEL_FRACTIONS)

    if folds < 2:
        parser.error("--folds must be at least 2.")
    if not seeds:
        parser.error("At least one seed is required.")
    if any(not 0 < fraction < 1 for fraction in label_fractions):
        parser.error("Every label fraction must be strictly between 0 and 1.")

    # Each selective run gets isolated outputs. The all-mode retains the
    # project's established output locations for backward compatibility.
    if experiment == "all":
        if args.config:
            run_root = ROOT / "outputs" / "phase5" / "quick_test"
            report_dir = run_root / "results"
            output_roots = {
                "phase2": run_root / "phase2",
                "phase3": run_root / "phase3",
                "phase4": run_root / "phase4",
            }
        else:
            report_dir = ROOT / "outputs" / "phase5"
            output_roots = {
                "phase2": ROOT / "outputs" / "phase2",
                "phase3": ROOT / "outputs" / "phase3",
                "phase4": ROOT / "outputs" / "phase4",
            }
    else:
        run_root = ROOT / "outputs" / "phase5" / "experiments" / experiment
        if args.config:
            run_root = run_root / "quick_test"
        report_dir = run_root / "results"
        output_roots = {
            "phase2": run_root / "phase2",
            "phase3": run_root / "phase3",
            "phase4": run_root / "phase4",
        }

    # Apply output roots in memory only; no Phase 2/3/4 source or config changes.
    phase2.OUT_DIR = output_roots["phase2"]
    phase3.OUT_DIR = output_roots["phase3"]
    phase4.OUTPUT_ROOT = output_roots["phase4"]

    run_comparison = experiment in ("all", "comparison")
    run_ablation = experiment in ("all", "ablation")
    run_leakage = experiment in ("all", "leakage")
    run_label_efficiency = experiment in ("all", "label_efficiency")

    print("\n========== PHASE 5 EXECUTION PLAN ==========")
    print(f"Experiment: {experiment}")
    print(f"Datasets: {datasets}")
    print(f"Seeds: {seeds} | folds: {folds}")
    print(f"Label-efficiency fractions: {label_fractions if run_label_efficiency else 'not selected'}")
    if run_comparison:
        print(f"Comparison: 9 Phase 2 methods + improved span_masked_ssl at ratio={CANONICAL_MASK_RATIO}, span={CANONICAL_SPAN_LENGTH}")
    if run_ablation:
        print("Ablation: configured mask-ratio × span-length grid")
    if run_leakage:
        print("Leakage: random_window and subject split strategies")
    print(f"Output roots: {output_roots}")
    print(f"Reports: {report_dir}")
    if args.config:
        print(f"External config: {args.config.resolve()}")
    else:
        print("Config source: each phase's own configs/<dataset>.json")
    if args.plan_only:
        return

    report_dir.mkdir(parents=True, exist_ok=True)

    # All experiments consume the same preprocessed window cache. Existing
    # caches are validated and reused; missing caches are built from Phase 0.
    ensure_preprocessing_caches(datasets)

    phase3_grids: dict[str, tuple[list[float], list[int]]] = {}

    # A. Ten-method comparison: nine Phase 2 methods plus the improved Phase 3
    # method at the canonical masking configuration (not the full ablation grid).
    if run_comparison:
        for dataset in datasets:
            p2_cfg = read_config(PHASE2_DIR, dataset, args.config)
            print(f"\n========== TEN-METHOD COMPARISON | {dataset.upper()} | PHASE 2 ==========")
            phase2.run_dataset(dataset, p2_cfg, PHASE2_METHODS, seeds, folds)

            if not run_ablation:
                p3_cfg = read_config(PHASE3_DIR, dataset, args.config)
                print(f"\n========== TEN-METHOD COMPARISON | {dataset.upper()} | SPAN MASKED SSL ==========")
                phase3.run_dataset(
                    dataset, p3_cfg, seeds, folds,
                    [CANONICAL_MASK_RATIO], [CANONICAL_SPAN_LENGTH],
                )

    # B. Masking ablation: only the improved span-masked method over the full grid.
    if run_ablation:
        for dataset in datasets:
            cfg = read_config(PHASE3_DIR, dataset, args.config)
            ratios = cfg.get("phase3_mask_ratios", [0.25, 0.4, 0.6])
            spans = cfg.get("phase3_span_lengths", [8, 16, 32])
            phase3_grids[dataset] = (ratios, spans)
            print(f"\n========== MASKING ABLATION | {dataset.upper()} | ratios={ratios} spans={spans} ==========")
            phase3.run_dataset(dataset, cfg, seeds, folds, ratios, spans)

    # C. Leakage experiment: only Phase 4, comparing the two split strategies.
    if run_leakage:
        for dataset in datasets:
            cfg = read_config(PHASE4_DIR, dataset, args.config)
            ratios = cfg.get("phase3_mask_ratios", [0.25, 0.4, 0.6])
            spans = cfg.get("phase3_span_lengths", [8, 16, 32])
            print(f"\n========== LEAKAGE EXPERIMENT | {dataset.upper()} ==========")
            phase4.run_dataset(
                dataset, cfg, seeds, folds, ratios, spans,
                ["random_window", "subject"],
            )

    # D. Label-efficiency: rerun Phase 2 methods and the canonical Phase 3
    # method independently for each requested label fraction.
    label_frames = []
    if run_label_efficiency:
        label_root = report_dir / "label_sweep"
        original_p2_out, original_p3_out = phase2.OUT_DIR, phase3.OUT_DIR
        try:
            for fraction in label_fractions:
                tag = f"fraction_{fraction:g}".replace(".", "p")
                phase2.OUT_DIR = label_root / tag / "phase2"
                phase3.OUT_DIR = label_root / tag / "phase3"
                for dataset in datasets:
                    p2_cfg = read_config(PHASE2_DIR, dataset, args.config)
                    p2_cfg["few_shot_fraction"] = fraction
                    print(f"\n========== LABEL EFFICIENCY | {dataset.upper()} | {fraction:.1%} | PHASE 2 ==========")
                    phase2.run_dataset(dataset, p2_cfg, PHASE2_METHODS, seeds, folds)
                    p2_df = read_csv(phase2.OUT_DIR / dataset / "runs.csv")
                    if not p2_df.empty:
                        p2_df = p2_df[p2_df.method.isin(PHASE2_METHODS)].copy()
                        p2_df["label_fraction"] = fraction
                        p2_df["config"] = json.dumps(p2_cfg, sort_keys=True)
                        if "labelled_windows" not in p2_df:
                            p2_df["labelled_windows"] = pd.to_numeric(p2_df.get("few_shot_windows"), errors="coerce")
                        label_frames.append(p2_df)

                    p3_cfg = read_config(PHASE3_DIR, dataset, args.config)
                    p3_cfg["few_shot_fraction"] = fraction
                    print(f"\n========== LABEL EFFICIENCY | {dataset.upper()} | {fraction:.1%} | PHASE 3 ==========")
                    phase3.run_dataset(
                        dataset, p3_cfg, seeds, folds,
                        [CANONICAL_MASK_RATIO], [CANONICAL_SPAN_LENGTH],
                    )
                    p3_df = read_csv(phase3.OUT_DIR / dataset / "runs.csv")
                    if not p3_df.empty:
                        p3_df = p3_df[
                            (p3_df.method == "span_masked_ssl")
                            & np.isclose(pd.to_numeric(p3_df.mask_ratio, errors="coerce"), CANONICAL_MASK_RATIO)
                            & (pd.to_numeric(p3_df.span_length, errors="coerce") == CANONICAL_SPAN_LENGTH)
                        ].copy()
                        # The CSV is append-only. Keep only rows for this fraction's
                        # output location and tag them with its actual label budget.
                        p3_df["label_fraction"] = fraction
                        p3_df["config"] = json.dumps(p3_cfg, sort_keys=True)
                        p3_df["labelled_windows"] = pd.to_numeric(p3_df.get("few_shot_windows"), errors="coerce")
                        label_frames.append(p3_df)
        finally:
            phase2.OUT_DIR, phase3.OUT_DIR = original_p2_out, original_p3_out

        if not label_frames:
            raise RuntimeError("No label-efficiency experiment rows were generated.")
        label_runs = pd.concat(label_frames, ignore_index=True, sort=False)
        full_label_mask = label_runs["method"] == "supervised_cnn_100pct"
        label_runs.loc[full_label_mask, "label_fraction"] = 1.0
        if "train_windows" in label_runs:
            label_runs.loc[full_label_mask, "labelled_windows"] = label_runs.loc[full_label_mask, "train_windows"]
        baseline = label_runs[full_label_mask].drop_duplicates(
            subset=[c for c in ["dataset", "method", "seed", "fold"] if c in label_runs],
            keep="first",
        )
        label_runs = pd.concat([label_runs[~full_label_mask], baseline], ignore_index=True)
        identity = [c for c in [
            "dataset", "method", "seed", "fold", "label_fraction", "mask_ratio", "span_length"
        ] if c in label_runs]
        label_runs = label_runs.drop_duplicates(subset=identity, keep="last")
        label_runs.to_csv(report_dir / "label_efficiency_runs.csv", index=False)

    # USC-HAD diagnostics require both comparison checkpoints. Do not launch
    # them for ablation-only, label-only or leakage-only runs.
    if run_comparison and "uschad" in datasets:
        print("\n========== USC-HAD DIAGNOSTICS ==========")
        uschad_cfg = read_config(PHASE2_DIR, "uschad", args.config)
        export_uschad_diagnostics(
            phase2, phase3, output_roots["phase2"], output_roots["phase3"],
            report_dir, seeds, folds, uschad_cfg,
        )

    # Consolidate only the selected experiment's logs and create only its
    # relevant deliverables. This avoids requiring outputs from skipped runs.
    if experiment == "all":
        log = collect_run_log(output_roots, report_dir, datasets, args.config)
        main_table = build_main_table(log, report_dir, datasets)
        leakage = build_leakage_table(output_roots, report_dir, datasets)
        ablation = build_mask_ablation(log, report_dir)
        label_efficiency = build_label_efficiency(report_dir)
        excel_path = write_excel(report_dir, log, main_table, leakage, label_efficiency, ablation)
        write_report(report_dir, main_table, leakage, label_efficiency, ablation,
                     excel_path, datasets, seeds, folds, label_fractions)
    else:
        if experiment in ("comparison", "ablation", "leakage"):
            log = collect_run_log(output_roots, report_dir, datasets, args.config)
            log.to_csv(report_dir / "experiment_runs.csv", index=False)
        if experiment == "comparison":
            main_table = build_main_table(log, report_dir, datasets)
        elif experiment == "ablation":
            ablation = build_mask_ablation(log, report_dir)
        elif experiment == "leakage":
            leakage = build_leakage_table(output_roots, report_dir, datasets)
        elif experiment == "label_efficiency":
            label_efficiency = build_label_efficiency(report_dir)

        manifest = {
            "experiment": experiment,
            "datasets": datasets,
            "seeds": seeds,
            "folds": folds,
            "label_fractions": label_fractions if run_label_efficiency else [],
            "config_mode": "external_config" if args.config else "original_per_phase_configs",
            "output_roots": {key: str(value.relative_to(ROOT)) for key, value in output_roots.items()},
            "report_directory": str(report_dir.relative_to(ROOT)),
        }
        (report_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"\n========== PHASE 5 {experiment.upper()} COMPLETE ==========")
    print(f"Experiment outputs: {report_dir}")


if __name__ == "__main__":
    main()
