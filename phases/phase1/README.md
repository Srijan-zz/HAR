# Phase 1 — Subject-grouped few-shot evaluation

Phase 1 reuses Phase 0's dataset loaders, window generation, train-only normalization,
masked encoder architecture, and masked reconstruction pretraining implementation.
It does not modify Phase 0.

## Protocol

- 5-fold `GroupKFold`, grouped by subject.
- Masked SSL pretraining uses only the unlabelled remainder of the training-subject windows.
- Support set: exactly N examples per training class, for N = 1, 5, 10, 50.
- Five independent support-set draws per N, fold, and seed.
- Frozen encoder embeddings for both classifiers.
- Cosine-distance KNN and a logistic-regression linear probe.
- Three seeds: 42, 123, 2026.
- Accuracy and macro-F1; folds/draws are averaged within each seed, then mean and sample standard deviation are reported across the three seed-level scores.

## Run from project root

```bash
python run_phase.py --phase phase1 --dataset pamap2
python run_phase.py --phase phase1 --dataset wisdm
python run_phase.py --phase phase1 --dataset motionsense
python run_phase.py --phase phase1 --dataset uschad
python run_phase.py --phase phase1 --all
```

## Outputs

For each dataset, results are written under `outputs/phase1/<dataset>/`:

- `runs.csv`: every seed/fold/N/draw/classifier result.
- `seed_results.csv`: fold/draw averages for each seed.
- `summary.csv`: final mean and standard deviation across seeds.
- `summary.json`: same final summary in JSON format.

The run count is 3 seeds × 5 folds × 4 shot counts × 5 draws = 300 independent SSL pretraining runs per dataset.

## Notes

- A class needs at least N+1 training windows in every fold: N support windows and at least one remaining unlabelled window. The pipeline raises an error rather than silently changing N.
- If a class occurs only in a held-out fold and is absent from that fold's training subjects, its test windows are excluded with a warning because neither classifier can be trained to predict that class.
- `LogisticRegression` is the linear probe. It is fitted only on support embeddings; encoder parameters remain frozen.
