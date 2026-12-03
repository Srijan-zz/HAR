# HAR — Phase-by-Phase Local-Data Pipeline

## Folder Structure
```text
HAR_Phase0_Final/
  run_phase.py                 # Run any phase and dataset from the root
  new_phase.py                 # Clone an existing phase to start a new weekly/phase snapshot
  requirements.txt
  data/                        # Shared across all phases (do not duplicate)
    pamap2/                    # Recursively contains Protocol/ and Optional/ .dat files
    wisdm/                     # Contains WISDM_ar_v1.1_raw.txt
    motionsense/               # Extracted Kaggle MotionSense tree; activity folders contain sub_N.csv
    uschad/                    # Extracted USC-HAD subject folders, CSV + paired TXT files
  phases/
    phase0/                    # Frozen Phase 0 code & configs
      har_pipeline_phase0.py
      configs/{pamap2,wisdm,motionsense,uschad}.json
    # phase1/, phase2/, ... created with new_phase.py
  outputs/                     # Generated per phase: outputs/<phase>/<dataset>/
    phase0/{pamap2,wisdm,motionsense,uschad}/
```

All phase configs point to the shared `data/` folder via `"data_root": "../../data/<dataset>"` and isolate results per phase via `"output_dir": "../../outputs/<phase>"`.

## Environment Setup
```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Running a Phase
From the project root using `run_phase.py`:
```powershell
python run_phase.py --phase phase0 --dataset pamap2
python run_phase.py --phase phase0 --dataset wisdm motionsense uschad
python run_phase.py --phase phase0 --all
```

Or run a phase script directly:
```powershell
python phases/phase0/har_pipeline_phase0.py --config phases/phase0/configs/pamap2.json
```

## Starting a New Phase
Clone the previous phase to keep an immutable weekly/phase-by-phase record of both scripts and configs:
```powershell
python new_phase.py --from phase0 --to phase1
```
This copies `phases/phase0/` into `phases/phase1/`, renames `har_pipeline_phase0.py` to `har_pipeline_phase1.py`, and updates each config's `output_dir` to `../../outputs/phase1` while keeping `data_root` pointing to the shared `data/` directory.

## Phase 0 Rules (preserved in `phases/phase0/`)
- Local files only: no KaggleHub calls and no downloads during training.
- PAMAP2: each `.dat` file separately; subject from filename; 18 channels (acc16g XYZ + gyro XYZ on hand/chest/ankle); ignore activity 0; split at contiguous activity changes.
- WISDM: original v1.1 raw file, 36-user check; 3 axes; split contiguous user/activity runs.
- MotionSense: same malekzadeh Kaggle dataset and same 15 activity-trial folders; subjects 1–24; userAcceleration XYZ + rotationRate XYZ.
- USC-HAD: CSV files separately; subject from containing folder; activity from paired TXT, with `aNtN` filename fallback; 6 accelerometer + gyroscope columns.
- All datasets: 2.56 s windows, 50% overlap, never cross a recording/activity/subject boundary; deterministic subject-wise split; train-subject-only normalization; masked SSL on unlabeled training-subject windows; stratified 10% few-shot support; KNN on held-out subjects.
