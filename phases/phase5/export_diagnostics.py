from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "phases" / "phase2"))
from run_phase2 import cache_path, subject_folds, normalize, fewshot_indices, encode, seed_all
from ssl_methods import HAREncoder

def load_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=False)

def main():
    ap = argparse.ArgumentParser(description="Export USC-HAD out-of-fold predictions and matched random/masked embeddings.")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42,123,456])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--max-windows-per-fold", type=int, default=500)
    args = ap.parse_args()

    dataset = "uschad"
    pack = np.load(cache_path(dataset))
    X = pack["X"].astype(np.float32)
    y = pack["y"].astype(str)
    subjects = pack["subjects"].astype(str)
    cfg = json.loads((ROOT / "phases" / "phase2" / "configs" / "uschad.json").read_text())
    p2 = pd.read_csv(ROOT / "outputs" / "phase2" / dataset / "runs.csv")
    p3 = pd.read_csv(ROOT / "outputs" / "phase3" / dataset / "runs.csv")
    p2 = p2[p2.method == "random_encoder_knn"]
    p3 = p3[(p3.method == "span_masked_ssl") &
            np.isclose(p3.mask_ratio.astype(float), 0.25) &
            (p3.span_length.astype(int) == 16)]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    prediction_rows, embedding_rows = [], []

    for seed in args.seeds:
        seed_all(seed)
        folds = subject_folds(subjects, args.folds, seed)
        for fold, test_subjects in enumerate(folds):
            p2row = p2[(p2.seed == seed) & (p2.fold == fold)]
            p3row = p3[(p3.seed == seed) & (p3.fold == fold)]
            if p2row.empty or p3row.empty:
                print(f"[WARN] Missing checkpoint for seed={seed}, fold={fold}; skipped.")
                continue
            train_mask = ~np.isin(subjects, list(test_subjects))
            test_mask = ~train_mask
            Xtr, Xte = X[train_mask], X[test_mask]
            ytr, yte = y[train_mask], y[test_mask]
            Xtr, Xte, mean, std = normalize(Xtr, Xte)
            le = LabelEncoder()
            ytr_enc = le.fit_transform(ytr)
            keep = np.isin(yte, le.classes_)
            Xte, yte = Xte[keep], yte[keep]
            yte_enc = le.transform(yte)
            support = fewshot_indices(ytr_enc, float(cfg.get("few_shot_fraction", .1)), seed + fold)

            p2ckpt = ROOT / str(p2row.iloc[-1].checkpoint)
            p3ckpt = ROOT / str(p3row.iloc[-1].checkpoint)
            random_state = load_checkpoint(p2ckpt)
            masked_state = load_checkpoint(p3ckpt)
            channels, hidden, dim = X.shape[-1], int(cfg.get("hidden_dim",128)), int(cfg.get("embed_dim",64))

            random_encoder = HAREncoder(channels, hidden, dim).to(device)
            random_encoder.load_state_dict(random_state["encoder_state_dict"])
            masked_encoder = HAREncoder(channels, hidden, dim).to(device)
            masked_encoder.load_state_dict(masked_state["encoder_state_dict"])

            random_support = encode(random_encoder, Xtr[support], device)
            random_test = encode(random_encoder, Xte, device)
            knn = KNeighborsClassifier(n_neighbors=max(1,min(int(cfg.get("knn_k",5)),len(support))),
                                       metric="cosine", weights="distance")
            knn.fit(random_support, ytr_enc[support])
            random_pred = knn.predict(random_test)

            masked_support = encode(masked_encoder, Xtr[support], device)
            masked_test = encode(masked_encoder, Xte, device)
            probe = LogisticRegression(max_iter=int(cfg.get("probe_max_iter",1000)),
                                       class_weight="balanced", C=float(cfg.get("probe_C",1.0)),
                                       random_state=seed)
            probe.fit(masked_support, ytr_enc[support])
            masked_pred = probe.predict(masked_test)
            prediction_rows.extend({"y_true": truth, "y_pred": pred, "seed": seed, "fold": fold}
                                   for truth, pred in zip(le.inverse_transform(yte_enc),
                                                          le.inverse_transform(masked_pred)))

            rng = np.random.default_rng(seed * 1000 + fold)
            take = np.arange(len(Xte))
            if len(take) > args.max_windows_per_fold:
                take = np.sort(rng.choice(take, args.max_windows_per_fold, replace=False))
            labels = le.inverse_transform(yte_enc[take])
            for method, emb in [("random_encoder", random_test[take]), ("span_masked_ssl", masked_test[take])]:
                for label, vector in zip(labels, emb):
                    row = {"method": method, "label": label, "seed": seed, "fold": fold}
                    row.update({f"embedding_{i}": float(v) for i, v in enumerate(vector)})
                    embedding_rows.append(row)
            print(f"Exported diagnostics seed={seed} fold={fold}: {len(take)} matched windows")

    if not prediction_rows or not embedding_rows:
        raise RuntimeError("No diagnostics exported. Confirm Phase 2 random_encoder_knn and Phase 3 ratio=.25/span=16 runs exist.")
    out = ROOT / "outputs" / "phase5" / "diagnostics"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(prediction_rows).to_csv(out / "uschad_predictions.csv", index=False)
    pd.DataFrame(embedding_rows).to_csv(out / "encoder_embeddings.csv", index=False)
    print(f"Saved diagnostic CSVs under {out}")

if __name__ == "__main__":
    main()
