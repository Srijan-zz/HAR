# Phase 5 — One-command experiment execution and results package

Phase 5 is the single entry point for running the experiments required by the final HAR project and generating the consolidated report. You do **not** need to launch Phase 2, Phase 3, or Phase 4 separately.

## Normal full-project run

From the project root:

```bash
python phases/phase5/run_phase5.py
```

The default run:

- Reads Phase 2 settings from `phases/phase2/configs/<dataset>.json`.
- Reads Phase 3 settings from `phases/phase3/configs/<dataset>.json`.
- Reads Phase 4 settings from `phases/phase4/configs/<dataset>.json`.
- Uses the existing defaults of seeds `[42, 123, 456]` and 5 folds.
- Runs all four datasets: MotionSense, PAMAP2, USC-HAD, and WISDM.
- Runs the nine Phase 2 methods, excluding its obsolete `span_masked_ssl` implementation.
- Runs the improved `span_masked_ssl` implementation from Phase 3 over the mask-ratio/span-length grid already present in each Phase 3 config.
- Runs Phase 4 leakage evaluation for both `random_window` and `subject` splits.
- Runs the label-efficiency sweep. Only `few_shot_fraction` is varied for this dedicated analysis; every other hyperparameter is copied from the original phase config and remains unchanged.
- Generates the USC-HAD confusion matrix and random-vs-masked encoder t-SNE plot.

## Generated outputs

Normal run outputs are written to the existing `outputs/phase2`, `outputs/phase3`, and `outputs/phase4` locations. The consolidated results are written to `outputs/phase5/`:

- `all_runs.csv` — run ID, phase, dataset, method, config, seed, fold, score, timing, and checkpoint information.
- `main_table_macro_f1.csv` and `main_table_long.csv` — 10 methods × 4 datasets, macro-F1 mean ± standard deviation.
- `label_efficiency_runs.csv`, `label_efficiency.csv`, and one label-efficiency plot per dataset.
- `leakage_gap_table.csv` — consolidated Phase 4 leakage gaps.
- `mask_ratio_ablation.csv` and `mask_ratio_ablation.png`.
- `uschad_confusion_matrix.png`.
- `uschad_tsne_random_vs_masked.png`.
- `phase5_results.xlsx` — workbook with Run Log, Main Comparison, Label Efficiency, Leakage Gap, and Mask Ablation sheets.
- `results_report.md` and `manifest.json`.

## Optional quick test — separate config file required

The normal project configs are never edited. To run a quick test, create a **separate JSON file outside the original phase config folders** and explicitly pass it with `--config`. The file is used for Phase 2, Phase 3, and Phase 4 for the selected dataset. It may include `seeds`, `folds`, and `label_fractions` to limit the test run.

Example quick-test config (save as `quick_test.json` somewhere outside the original config folders):

```json
{
  "dataset": "uschad",
  "epochs": 2,
  "batch_size": 256,
  "learning_rate": 0.001,
  "weight_decay": 0.00001,
  "hidden_dim": 128,
  "embed_dim": 64,
  "temperature": 0.2,
  "mask_ratio": 0.25,
  "few_shot_fraction": 0.1,
  "probe_max_iter": 1000,
  "probe_C": 1.0,
  "supervised_epochs": 2,
  "supervised_batch_size": 256,
  "supervised_learning_rate": 0.001,
  "supervised_weight_decay": 0.0001,
  "knn_k": 5,
  "rf_estimators": 20,
  "rf_max_features": "sqrt",
  "rf_min_samples_leaf": 1,
  "rf_n_jobs": -1,
  "span_mask_ratio": 0.25,
  "span_length": 16,
  "phase3_mask_ratios": [0.25],
  "phase3_span_lengths": [16],
  "seeds": [42],
  "folds": 2,
  "label_fractions": [0.1, 0.2]
}
```

Run it with:

```bash
python phases/phase5/run_phase5.py --dataset uschad --config quick_test.json
```

Quick-test experiment outputs and reports are isolated under `outputs/phase5/quick_test/`; they do not overwrite the normal Phase 2–4 output directories. The quick-test JSON is not copied into or written over any project config.

## Other useful commands

Print the planned execution without starting training:

```bash
python phases/phase5/run_phase5.py --plan-only
```

Run selected datasets with the original configs:

```bash
python phases/phase5/run_phase5.py --dataset uschad motionsense
```

## Compatibility note

The supplied Phase 2 runner contains a duplicate variable deletion that can raise `UnboundLocalError`. Phase 5 applies a narrowly scoped workaround to the in-memory source it loads; it does not edit `phases/phase2/run_phase2.py` or change any Phase 2 experiment logic/configuration.
