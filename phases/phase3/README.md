# Phase 3 — Improved span-masked SSL

Phase 3 changes **only the Phase 2 `span_masked_ssl` method**. It does not rerun
or modify the other Phase 2 SSL methods or the four Phase 2 baselines.

## What Phase 2 already had

In `phases/phase2/ssl_methods.py`:

- `make_span_mask(...)` creates contiguous temporal spans.
- `pretrain(...)`, in the `method == "span_masked_ssl"` branch, replaces masked
  values with zeros and reconstructs only masked sensor values.

Phase 3 reuses the existing span-mask generator, encoder, reconstruction head,
cached windows, subject-wise fold generation, train-only normalization, few-shot
support selection, and frozen-encoder logistic-regression evaluation.

## What Phase 3 changes

1. Replaces zero-fill corruption with a trainable mask token of shape
   `[1, 1, number_of_sensor_channels]`, broadcast across masked timesteps.
2. Optimizes the mask token jointly with the encoder and reconstruction head.
3. Keeps the masked-only reconstruction MSE objective.
4. Runs the ablation grid:
   - Mask ratio: `0.25`, `0.40`, `0.60`
   - Span length: `8`, `16`, `32` timesteps (configurable)

Only `span_masked_ssl` is trained in Phase 3. Phase 2 files are imported at
runtime; there is no copied `phase2_reference` directory.

## Required directory layout

Keep Phase 3 beside Phase 2:

```text
HAR_Phase0_Final/
├── outputs/
│   └── _cache/
│       ├── motionsense_...npz
│       ├── pamap2_...npz
│       ├── uschad_...npz
│       └── wisdm_...npz
└── phases/
    ├── phase2/
    │   ├── ssl_methods.py
    │   ├── run_phase2.py
    │   ├── baseline_methods.py
    │   └── configs/
    └── phase3/
        ├── run_phase3.py
        ├── span_masked_ssl.py
        └── configs/
```

The cache is the preprocessed sliding-window dataset created by the earlier
pipeline. Phase 3 reads the same `.npz` cache as Phase 2; it does not rebuild
the cache or require the raw dataset folders for each run.

## Install

From the project root, use the same Python environment as Phase 2:

```powershell
pip install -r phases/phase2/requirements_phase2.txt
```

## Run Phase 3

Run all default Phase 3 ablations for MotionSense:

```powershell
python phases/phase3/run_phase3.py --dataset motionsense --seeds 42 123 --folds 3
```

That command runs 2 seeds × 3 folds × 3 mask ratios × 3 span lengths =
**54 runs**.

Run one exact ablation only (useful for a quick test):

```powershell
python phases/phase3/run_phase3.py --dataset motionsense --seeds 42 --folds 3 --mask-ratios 0.25 --span-lengths 16
```

Run one mask ratio across every span length:

```powershell
python phases/phase3/run_phase3.py --dataset motionsense --seeds 42 123 --folds 3 --mask-ratios 0.4
```

Run one span length across every mask ratio:

```powershell
python phases/phase3/run_phase3.py --dataset motionsense --seeds 42 123 --folds 3 --span-lengths 16
```

Run the Phase 3 method on all four datasets:

```powershell
python phases/phase3/run_phase3.py --all --seeds 42 123 --folds 3
```

The Phase 3 runner accepts only `span_masked_ssl`, because that is the only
method Phase 3 is intended to update:

```powershell
python phases/phase3/run_phase3.py --dataset motionsense --method span_masked_ssl
```

## Run other methods independently

Phase 2 remains the place to run the original methods and baselines. For example:

```powershell
# One Phase 2 SSL method
python phases/phase2/run_phase2.py --dataset motionsense --method simclr --seeds 42 123 --folds 3

# Another Phase 2 SSL method
python phases/phase2/run_phase2.py --dataset motionsense --method ts_tcc --seeds 42 123 --folds 3

# One Phase 2 baseline
python phases/phase2/run_phase2.py --dataset motionsense --method random_encoder_knn --seeds 42 123 --folds 3
```

Use the exact baseline choices listed by the Phase 2 runner if selecting a
baseline; the six SSL choices and four baselines remain defined in Phase 2.

## Outputs

Phase 3 writes independently from Phase 2:

```text
outputs/phase3/<dataset>/
├── runs.csv
├── summary.csv
├── summary.json
└── checkpoints/
```

Each run row records its mask ratio and span length. Checkpoints contain the
trained encoder and the learned mask-token value, along with fold and
normalization metadata.

`runs.csv` appends completed runs. If you intentionally rerun the same
seed/fold/ratio/span combination, remove the old Phase 3 result CSV/checkpoints
first if you want a clean, non-duplicated result table.

## Important comparison note

For a fair Phase 2 vs Phase 3 comparison, use the same dataset cache, seed list,
fold count, subject-wise fold protocol, few-shot fraction, and downstream
evaluation settings. Phase 3 keeps the Phase 2 evaluation protocol by importing
its helper functions. Phase 2 source files are not edited.
