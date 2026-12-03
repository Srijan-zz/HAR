# Phase 2 — Six-method SSL comparison

This directory contains the six SSL methods plus the four requested non-SSL baselines (ten methods total):

1. `simclr` — SimCLR-style contrastive HAR pretraining (Tang et al., 2020 adaptation)
2. `ts_tcc` — TS-TCC temporal/contextual contrastive learning (Eldele et al., IJCAI 2021-inspired implementation)
3. `masked_reconstruction` — masked sensor reconstruction (Haresamudram et al., ISWC 2020-inspired implementation)
4. `contrastive_ssl` — project multi-scale temporal contrastive method
5. `predictive_ssl` — project future-segment representation prediction method
6. `span_masked_ssl` — project contiguous span-masked sensor reconstruction

## What is shared for a fair comparison

- Same cached windows and subject-wise five-fold partitioning for every method.
- Three default seeds: `42, 123, 456`.
- Five subject folds per seed.
- Training-subject windows are used for self-supervised pretraining without reading their labels.
- The same 10% per-class labelled support subset is used for the downstream linear probe.
- Held-out subjects are used only for final evaluation.
- Train-fold-only normalization; the same encoder family and embedding dimension.
- Accuracy and macro-F1 are recorded for every run.

Default total: 4 datasets × 3 seeds × 5 folds × 10 methods = **600 method-fold runs**. The six SSL methods each run 30 pretraining epochs; the two supervised CNN baselines each run 30 supervised epochs. The random-encoder and Random Forest baselines do not have neural-network training epochs. This is computationally substantial.

## Important implementation note

These are runnable PyTorch implementations/adaptations of the named research objectives, not the authors' original released repositories or bit-for-bit reproductions. In particular, TS-TCC is implemented with its temporal contrastive and contextual prediction principles, and the Haresamudram method with masked-signal reconstruction. If publication-level reproduction is required, the exact paper versions, augmentation details, architecture, and loss definitions should be pinned against the papers and their official code before reporting results.

## Required project layout

The script expects the original project layout:

```text
HAR_Phase0_Final/
  outputs/_cache/
    motionsense_r50_w256_o50.npz
    pamap2_r100_w256_o50.npz
    uschad_r100_w256_o50.npz
    wisdm_r20_w256_o50.npz
  phases/phase2/
    run_phase2.py
    ssl_methods.py
    configs/
```

Your uploaded ZIP already contained these four cached NPZ files, while the raw dataset directories were omitted. The Phase 2 runner uses the caches directly, so raw datasets are not needed for this run.

## Install

From the project root (same environment as Phase 0/1):

```powershell
pip install -r requirements.txt
```

## Run

From the project root:

```powershell
# All four datasets, all six SSL methods, 3 seeds × 5 folds
python phases/phase2/run_phase2.py --all

# One dataset
python phases/phase2/run_phase2.py --dataset wisdm

# Run only selected methods
python phases/phase2/run_phase2.py --dataset wisdm --method simclr ts_tcc

# Smoke test / smaller run (example: one seed, two folds, one method)
python phases/phase2/run_phase2.py --dataset wisdm --method simclr --seeds 42 --folds 2
```

## Outputs

Created under `outputs/phase2/<dataset>/`:

- `runs.csv` — one row per seed/fold/method, appended as runs finish
- `summary.csv` and `summary.json` — mean/std accuracy and macro-F1
- `checkpoints/<method>_s<seed>_f<fold>.pt` — encoder and fold metadata

The CSV is append-safe for interrupted runs, but rerunning the same command appends duplicate rows. Remove the relevant `runs.csv` and checkpoint files before a clean rerun, or use a fresh output directory.

## Methods and objective details

- **SimCLR:** two independently augmented views of each window; NT-Xent objective with paired positives and other batch examples as negatives.
- **TS-TCC:** temporal contrast between augmented views plus contextual prediction of one view's representation from the other.
- **Masked reconstruction:** randomly masks individual time positions and minimizes reconstruction MSE on masked sensor values.
- **Span-masked SSL:** masks contiguous temporal spans (rather than independently sampled points) and minimizes reconstruction MSE only over the hidden spans. The default span length is configurable.
- **Our contrastive SSL:** contrastive augmented views plus multi-scale agreement between full-window and temporal-crop embeddings.
- **Our predictive SSL:** predicts the representation of the later temporal segment from the earlier segment.

The project methods are intentionally distinct from the named paper adaptations. The five SSL methods use the same downstream frozen-encoder linear probe.

## Non-SSL baselines

- **Random encoder + KNN:** randomly initialized shared CNN encoder; no gradient updates; cosine KNN trained on the N-labelled support set.
- **Supervised CNN (N labels):** end-to-end CNN trained only on the same per-class N-labelled support set.
- **Hand-crafted + RF:** per-channel mean/std/min/max/median/quartiles/RMS/mean absolute difference, first-three-channel magnitude statistics, and pairwise channel correlations; Random Forest trained on the same support set.
- **Supervised CNN (100%):** same CNN architecture trained on all labelled windows from the training subjects. This is a fully supervised reference, not a theoretical maximum.

The 100% supervised model uses training-fold labels only; held-out subjects remain untouched until evaluation. It is expected to be a strong reference and is not directly label-budget-matched to the few-shot methods.
