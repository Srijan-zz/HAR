from __future__ import annotations

"""
One-command Phase 5 smoke test.

Runs every experiment needed to exercise the complete Phase 5 results package:
  * 9 Phase 2 methods (excluding the superseded Phase 2 span_masked_ssl)
  * improved Phase 3 span_masked_ssl canonical run + mask-ratio ablation
  * Phase 4 random-window vs subject-wise leakage experiment
  * genuine multi-budget label-efficiency sweep for all 10 methods
  * USC-HAD confusion matrix and random-vs-masked t-SNE
  * consolidated Phase 5 tables, plots, and all-runs spreadsheet

All smoke-test outputs are isolated under outputs/phase5/smoke_test.
Original Phase 0-4 configs and existing phase outputs are not modified.
"""

import argparse
import importlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
PHASE2_DIR = ROOT / "phases" / "phase2"
PHASE3_DIR = ROOT / "phases" / "phase3"
PHASE4_DIR = ROOT / "phases" / "phase4"
PHASE5_DIR = ROOT / "phases" / "phase5"
DATASETS = ["motionsense", "pamap2", "uschad", "wisdm"]

# Ensure imports resolve to the project's actual phase implementations.
for directory in (PHASE2_DIR, PHASE3_DIR, PHASE4_DIR, PHASE5_DIR):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

import run_phase2
import run_phase3
import run_phase4
import run_phase5
from ssl_methods import HAREncoder


def load_modules():
    return run_phase2, run_phase3, run_phase4, run_phase5


def load_config(dataset: str, epochs: int, rf_estimators: int) -> dict:
    source = PHASE2_DIR / "configs" / f"{dataset}.json"
    cfg = json.loads(source.read_text(encoding="utf-8"))
    # Smoke-only overrides. The source config remains untouched.
    cfg["epochs"] = epochs
    cfg["supervised_epochs"] = epochs
    cfg["rf_estimators"] = rf_estimators
    return cfg


def read_rows(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Expected experiment output was not created: {path}")
    return pd.read_csv(path)


def run_main_comparison(dataset, cfg, seeds, folds, workspace, ratios, span):
    print("\n" + "=" * 78)
    print("PHASE 5 SMOKE TEST — MAIN 10-METHOD COMPARISON")
    print("=" * 78)

    p2_out = workspace / "phase2"
    p3_out = workspace / "phase3"
    run_phase2.OUT_DIR = p2_out
    run_phase3.OUT_DIR = p3_out

    # Phase 2 contains six SSL names, including the superseded span method.
    # Exclude that one: Phase 3 owns the final updated implementation.
    phase2_methods = [
        method for method in (run_phase2.METHOD_NAMES + list(run_phase2.BASELINES))
        if method != "span_masked_ssl"
    ]
    if len(phase2_methods) != 9:
        raise RuntimeError(
            f"Expected 9 Phase 2 methods excluding old span_masked_ssl; got {phase2_methods}"
        )

    run_phase2.run_dataset(dataset, cfg, phase2_methods, seeds, folds)
    # Canonical Phase 3 ratio is .25. Additional ratios are included only to
    # prove the mask-ratio ablation pipeline works.
    run_phase3.run_dataset(dataset, cfg, seeds, folds, ratios, [span])

    p2 = read_rows(p2_out / dataset / "runs.csv")
    p3 = read_rows(p3_out / dataset / "runs.csv")
    if p2.method.nunique() != 9:
        raise RuntimeError(f"Phase 2 smoke output has {p2.method.nunique()} methods, expected 9.")
    if p3.method.nunique() != 1 or set(p3.method) != {"span_masked_ssl"}:
        raise RuntimeError("Phase 3 smoke output does not contain the updated span_masked_ssl method.")
    return phase2_methods


def run_leakage_experiment(dataset, cfg, seeds, folds, workspace, span):
    print("\n" + "=" * 78)
    print("PHASE 5 SMOKE TEST — PHASE 4 LEAKAGE EXPERIMENT")
    print("=" * 78)
    run_phase4.OUTPUT_ROOT = workspace / "phase4"
    run_phase4.run_dataset(
        dataset=dataset,
        cfg=cfg,
        seeds=seeds,
        folds=folds,
        mask_ratios=[0.25],
        span_lengths=[span],
        strategies=["random_window", "subject"],
    )
    leakage = workspace / "phase4" / dataset / "leakage_gap.csv"
    read_rows(leakage)
    return leakage


def run_label_budget_sweep(dataset, base_cfg, seeds, folds, workspace, fractions, span):
    print("\n" + "=" * 78)
    print("PHASE 5 SMOKE TEST — MULTI-BUDGET LABEL-EFFICIENCY SWEEP")
    print("=" * 78)

    phase2_methods = [
        method for method in (run_phase2.METHOD_NAMES + list(run_phase2.BASELINES))
        if method != "span_masked_ssl"
    ]
    all_frames = []

    for fraction in fractions:
        if not 0 < fraction < 1:
            raise ValueError(f"Label fraction must be between 0 and 1: {fraction}")
        cfg = dict(base_cfg)
        cfg["few_shot_fraction"] = fraction
        tag = f"fraction_{fraction:g}".replace(".", "p")
        budget_root = workspace / "label_sweep" / tag
        p2_out = budget_root / "phase2"
        p3_out = budget_root / "phase3"

        print(f"\n--- Label budget {fraction:.1%} ---", flush=True)
        run_phase2.OUT_DIR = p2_out
        run_phase2.run_dataset(dataset, cfg, phase2_methods, seeds, folds)
        p2 = read_rows(p2_out / dataset / "runs.csv")
        p2["label_fraction"] = fraction
        p2["labelled_windows"] = pd.to_numeric(p2["labelled_windows"], errors="coerce")
        p2["phase"] = "phase2"
        all_frames.append(p2)

        run_phase3.OUT_DIR = p3_out
        run_phase3.run_dataset(dataset, cfg, seeds, folds, [0.25], [span])
        p3 = read_rows(p3_out / dataset / "runs.csv")
        p3["label_fraction"] = fraction
        p3["labelled_windows"] = pd.to_numeric(p3["few_shot_windows"], errors="coerce")
        p3["phase"] = "phase3"
        all_frames.append(p3)

    combined = pd.concat(all_frames, ignore_index=True, sort=False)
    if combined.groupby("method")["labelled_windows"].nunique().min() < 2:
        raise RuntimeError(
            "Label-efficiency sweep did not produce at least two distinct N values per method. "
            "Try more separated label fractions."
        )
    output = workspace / "phase5"
    output.mkdir(parents=True, exist_ok=True)
    sweep_path = output / "label_efficiency_runs.csv"
    combined.to_csv(sweep_path, index=False)
    print(f"Saved genuine label-budget records: {sweep_path}")
    return sweep_path


def export_uschad_diagnostics(dataset, cfg, seeds, folds, workspace, max_windows):
    if dataset != "uschad":
        print("[INFO] USC-HAD diagnostic deliverables require --dataset uschad; skipped for this dataset.")
        return None

    print("\n" + "=" * 78)
    print("PHASE 5 SMOKE TEST — USC-HAD CONFUSION MATRIX + t-SNE")
    print("=" * 78)

    phase2_csv = workspace / "phase2" / dataset / "runs.csv"
    phase3_csv = workspace / "phase3" / dataset / "runs.csv"
    p2 = read_rows(phase2_csv)
    p3 = read_rows(phase3_csv)
    p2 = p2[p2.method == "random_encoder_knn"]
    p3 = p3[
        (p3.method == "span_masked_ssl")
        & np.isclose(pd.to_numeric(p3.mask_ratio), 0.25)
        & (pd.to_numeric(p3.span_length).astype(int) == 16)
    ]

    pack = np.load(run_phase2.cache_path(dataset))
    X = pack["X"].astype(np.float32)
    y = pack["y"].astype(str)
    subjects = pack["subjects"].astype(str)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    predictions, embedding_rows = [], []

    def load_checkpoint(row):
        path = ROOT / str(row.checkpoint)
        if not path.exists():
            raise FileNotFoundError(f"Diagnostic checkpoint missing: {path}")
        return torch.load(path, map_location="cpu", weights_only=False)

    for seed in seeds:
        folds_list = run_phase2.subject_folds(subjects, folds, seed)
        for fold, test_subjects in enumerate(folds_list):
            r2 = p2[(p2.seed == seed) & (p2.fold == fold)]
            r3 = p3[(p3.seed == seed) & (p3.fold == fold)]
            if r2.empty or r3.empty:
                raise RuntimeError(
                    f"Missing random/masked encoder checkpoint for seed={seed}, fold={fold}."
                )

            test_mask = np.isin(subjects, list(test_subjects))
            train_mask = ~test_mask
            Xtr, Xte = X[train_mask], X[test_mask]
            ytr, yte = y[train_mask], y[test_mask]
            Xtr, Xte, _, _ = run_phase2.normalize(Xtr, Xte)
            le = LabelEncoder()
            ytr_enc = le.fit_transform(ytr)
            keep = np.isin(yte, le.classes_)
            Xte, yte = Xte[keep], yte[keep]
            yte_enc = le.transform(yte)
            support = run_phase2.fewshot_indices(
                ytr_enc, float(cfg.get("few_shot_fraction", 0.1)), seed + fold
            )

            random_state = load_checkpoint(r2.iloc[-1])
            masked_state = load_checkpoint(r3.iloc[-1])
            channels = X.shape[-1]
            hidden = int(cfg.get("hidden_dim", 128))
            dim = int(cfg.get("embed_dim", 64))

            random_encoder = HAREncoder(channels, hidden, dim).to(device)
            random_encoder.load_state_dict(random_state["encoder_state_dict"])
            masked_encoder = HAREncoder(channels, hidden, dim).to(device)
            masked_encoder.load_state_dict(masked_state["encoder_state_dict"])

            random_support = run_phase2.encode(random_encoder, Xtr[support], device)
            random_test = run_phase2.encode(random_encoder, Xte, device)
            knn = KNeighborsClassifier(
                n_neighbors=max(1, min(int(cfg.get("knn_k", 5)), len(support))),
                metric="cosine",
                weights="distance",
            )
            knn.fit(random_support, ytr_enc[support])
            random_pred = knn.predict(random_test)

            masked_support = run_phase2.encode(masked_encoder, Xtr[support], device)
            masked_test = run_phase2.encode(masked_encoder, Xte, device)
            probe = LogisticRegression(
                max_iter=int(cfg.get("probe_max_iter", 1000)),
                class_weight="balanced",
                C=float(cfg.get("probe_C", 1.0)),
                random_state=seed,
            )
            probe.fit(masked_support, ytr_enc[support])
            masked_pred = probe.predict(masked_test)
            predictions.extend(
                {"y_true": truth, "y_pred": pred, "seed": seed, "fold": fold}
                for truth, pred in zip(le.inverse_transform(yte_enc), le.inverse_transform(masked_pred))
            )

            rng = np.random.default_rng(seed * 1000 + fold)
            take = np.arange(len(Xte))
            if len(take) > max_windows:
                take = np.sort(rng.choice(take, max_windows, replace=False))
            labels = le.inverse_transform(yte_enc[take])
            for method, embeddings in (
                ("random_encoder", random_test[take]),
                ("span_masked_ssl", masked_test[take]),
            ):
                for label, vector in zip(labels, embeddings):
                    row = {"method": method, "label": label, "seed": seed, "fold": fold}
                    row.update({f"embedding_{i}": float(v) for i, v in enumerate(vector)})
                    embedding_rows.append(row)

            del random_encoder, masked_encoder, probe, knn
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(
                f"  diagnostics seed={seed} fold={fold + 1}/{folds}: "
                f"{len(take)} matched t-SNE windows",
                flush=True,
            )

    out = workspace / "phase5" / "diagnostics"
    out.mkdir(parents=True, exist_ok=True)
    pred_df = pd.DataFrame(predictions)
    emb_df = pd.DataFrame(embedding_rows)
    pred_df.to_csv(out / "uschad_predictions.csv", index=False)
    emb_df.to_csv(out / "encoder_embeddings.csv", index=False)

    labels = sorted(set(pred_df.y_true.astype(str)) | set(pred_df.y_pred.astype(str)))
    cm = confusion_matrix(pred_df.y_true.astype(str), pred_df.y_pred.astype(str), labels=labels)
    fig, ax = plt.subplots(figsize=(9, 8))
    ConfusionMatrixDisplay(cm, display_labels=labels).plot(
        ax=ax, xticks_rotation=45, colorbar=False
    )
    ax.set_title("USC-HAD — out-of-fold confusion matrix (smoke test)")
    fig.tight_layout()
    fig.savefig(out / "uschad_confusion_matrix.png", dpi=200)
    plt.close(fig)

    emb_cols = [c for c in emb_df.columns if c.startswith("embedding_")]
    matrix = emb_df[emb_cols].to_numpy()
    if len(matrix) < 4:
        raise RuntimeError("Not enough matched embeddings to generate t-SNE.")
    perplexity = min(30, max(2, (len(matrix) - 1) // 3))
    coordinates = TSNE(
        n_components=2, random_state=42, init="pca",
        learning_rate="auto", perplexity=perplexity,
    ).fit_transform(matrix)
    plot_df = emb_df.copy()
    plot_df["tsne_1"], plot_df["tsne_2"] = coordinates[:, 0], coordinates[:, 1]
    fig, ax = plt.subplots(figsize=(8, 6))
    for method, group in plot_df.groupby("method"):
        ax.scatter(group.tsne_1, group.tsne_2, s=10, alpha=.65, label=method)
    ax.set_title("USC-HAD embeddings: random vs span-masked encoder (smoke test)")
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "uschad_tsne_random_vs_masked.png", dpi=200)
    plt.close(fig)
    return out


def consolidate(dataset, workspace, result_dir):
    print("\n" + "=" * 78)
    print("PHASE 5 SMOKE TEST — CONSOLIDATE TABLES AND PLOTS")
    print("=" * 78)

    run_phase5.OUTPUTS = workspace
    run_phase5.DATASETS = [dataset]
    log = run_phase5.build_run_log([dataset])
    table = run_phase5.build_main_table(log, [dataset])
    run_phase5.build_leakage_table([dataset])
    run_phase5.plot_mask_ablation(log)
    run_phase5.plot_label_efficiency(log)

    result_dir.mkdir(parents=True, exist_ok=True)
    generated = workspace / "phase5"
    for path in generated.iterdir():
        destination = result_dir / path.name
        if path.is_dir():
            if destination.exists():
                shutil.rmtree(destination)
            shutil.copytree(path, destination)
        elif path.is_file():
            shutil.copy2(path, destination)

    # Copy Phase 4 leakage artifact already consolidated by Phase 5, plus
    # diagnostic images/CSVs, into the stable smoke-test results directory.
    missing = []
    expected = [
        "all_runs.csv",
        "main_table_long.csv",
        "main_table_macro_f1.csv",
        "leakage_gap_table.csv",
        "mask_ratio_ablation.csv",
        "mask_ratio_ablation.png",
        "label_efficiency.csv",
        f"label_efficiency_{dataset}.png",
        "label_efficiency_runs.csv",
    ]
    for name in expected:
        if not (result_dir / name).exists():
            missing.append(name)
    if dataset == "uschad":
        for name in (
            "uschad_confusion_matrix.png",
            "uschad_tsne_random_vs_masked.png",
        ):
            if not (result_dir / "diagnostics" / name).exists():
                missing.append(f"diagnostics/{name}")

    if missing:
        raise RuntimeError(
            "Smoke test completed with missing deliverables: " + ", ".join(missing)
        )

    # Consolidated workbook: one file with the run log and all result tables.
    workbook_path = result_dir / "phase5_results.xlsx"
    with pd.ExcelWriter(workbook_path, engine="openpyxl") as writer:
        pd.read_csv(result_dir / "all_runs.csv").to_excel(
            writer, sheet_name="Run Log", index=False
        )
        pd.read_csv(result_dir / "main_table_macro_f1.csv").to_excel(
            writer, sheet_name="Main Comparison", index=True
        )
        pd.read_csv(result_dir / "main_table_long.csv").to_excel(
            writer, sheet_name="Main Detail", index=False
        )
        pd.read_csv(result_dir / "label_efficiency.csv").to_excel(
            writer, sheet_name="Label Efficiency", index=False
        )
        pd.read_csv(result_dir / "leakage_gap_table.csv").to_excel(
            writer, sheet_name="Leakage Gap", index=False
        )
        pd.read_csv(result_dir / "mask_ratio_ablation.csv").to_excel(
            writer, sheet_name="Mask Ablation", index=False
        )
    expected.append("phase5_results.xlsx")
    manifest = {
        "profile": "smoke_test",
        "dataset": dataset,
        "expected_methods": 10,
        "main_table_methods": int(table.method.nunique()),
        "main_table_rows": int(len(table)),
        "missing_deliverables": [],
        "result_directory": str(result_dir.relative_to(ROOT)),
    }
    (result_dir / "smoke_test_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print("\nALL REQUESTED SMOKE-TEST DELIVERABLES GENERATED:")
    for name in expected:
        print(f"  [OK] {name}")
    if dataset == "uschad":
        print("  [OK] diagnostics/uschad_confusion_matrix.png")
        print("  [OK] diagnostics/uschad_tsne_random_vs_masked.png")
    print(f"\nResults directory: {result_dir}")
    return manifest


def main():
    parser = argparse.ArgumentParser(
        description="Run every Phase 5 results-package experiment and export in one command."
    )
    parser.add_argument("--dataset", choices=DATASETS, default="uschad")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--folds", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--rf-estimators", type=int, default=20)
    parser.add_argument("--label-fractions", nargs="+", type=float, default=[0.10, 0.20])
    parser.add_argument("--mask-ratios", nargs="+", type=float, default=[0.25, 0.40])
    parser.add_argument("--span-length", type=int, default=16)
    parser.add_argument("--max-tsne-windows", type=int, default=100)
    parser.add_argument(
        "--resume", action="store_true",
        help="Keep the existing isolated smoke workspace (default: start clean).",
    )
    args = parser.parse_args()

    if args.folds < 2:
        parser.error("--folds must be at least 2.")
    if args.epochs < 1 or args.rf_estimators < 1:
        parser.error("--epochs and --rf-estimators must be positive.")
    if len(args.label_fractions) < 2:
        parser.error("At least two --label-fractions are required for a curve.")
    if any(not 0 < f < 1 for f in args.label_fractions):
        parser.error("Every label fraction must be between 0 and 1.")
    if any(not 0 < r < 1 for r in args.mask_ratios):
        parser.error("Every mask ratio must be between 0 and 1.")

    smoke_root = ROOT / "outputs" / "phase5" / "smoke_test"
    workspace = smoke_root / "workspace"
    result_dir = smoke_root / "results"
    if not args.resume:
        if workspace.exists():
            shutil.rmtree(workspace)
        if result_dir.exists():
            shutil.rmtree(result_dir)
    workspace.mkdir(parents=True, exist_ok=True)

    cfg = load_config(args.dataset, args.epochs, args.rf_estimators)
    started = time.time()
    print("PHASE 5 ONE-COMMAND SMOKE TEST")
    print(f"Dataset: {args.dataset}")
    print(f"Seeds: {args.seeds} | folds: {args.folds} | epochs: {args.epochs}")
    print(f"Label fractions: {args.label_fractions}")
    print(f"Mask ratios: {args.mask_ratios} | span length: {args.span_length}")
    print("Original Phase 0-4 configs and outputs will not be modified.")

    run_main_comparison(
        args.dataset, cfg, args.seeds, args.folds,
        workspace, args.mask_ratios, args.span_length,
    )
    run_leakage_experiment(
        args.dataset, cfg, args.seeds, args.folds, workspace, args.span_length
    )
    run_label_budget_sweep(
        args.dataset, cfg, args.seeds, args.folds,
        workspace, args.label_fractions, args.span_length,
    )
    export_uschad_diagnostics(
        args.dataset, cfg, args.seeds, args.folds,
        workspace, args.max_tsne_windows,
    )
    manifest = consolidate(args.dataset, workspace, result_dir)
    manifest["elapsed_seconds"] = round(time.time() - started, 2)
    (result_dir / "smoke_test_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"\nCompleted in {manifest['elapsed_seconds']:.1f} seconds.")


if __name__ == "__main__":
    main()
