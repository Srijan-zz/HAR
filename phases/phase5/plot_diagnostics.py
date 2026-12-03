from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.manifold import TSNE

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "phase5"
DIAG = OUT / "diagnostics"

def main():
    parser = argparse.ArgumentParser(description="Create Phase 5 confusion-matrix and t-SNE figures from exported diagnostics.")
    parser.add_argument("--predictions", default=str(DIAG / "uschad_predictions.csv"))
    parser.add_argument("--embeddings", default=str(DIAG / "encoder_embeddings.csv"))
    args = parser.parse_args()
    pred_path, emb_path = Path(args.predictions), Path(args.embeddings)
    if pred_path.exists():
        df = pd.read_csv(pred_path)
        required = {"y_true", "y_pred"}
        if not required.issubset(df.columns):
            raise ValueError(f"{pred_path} must contain columns {sorted(required)}")
        labels = sorted(set(df.y_true.astype(str)) | set(df.y_pred.astype(str)))
        cm = confusion_matrix(df.y_true.astype(str), df.y_pred.astype(str), labels=labels)
        fig, ax = plt.subplots(figsize=(9, 8))
        ConfusionMatrixDisplay(cm, display_labels=labels).plot(ax=ax, xticks_rotation=45, colorbar=False)
        ax.set_title("USC-HAD — out-of-fold confusion matrix")
        fig.tight_layout()
        fig.savefig(OUT / "uschad_confusion_matrix.png", dpi=220)
        plt.close(fig)
    else:
        print(f"[WARN] Missing {pred_path}; confusion matrix not generated.")
    if emb_path.exists():
        df = pd.read_csv(emb_path)
        emb_cols = [c for c in df.columns if c.startswith("embedding_")]
        if not {"method", "label"}.issubset(df.columns) or len(emb_cols) < 2:
            raise ValueError("Embedding CSV needs method, label, and embedding_0... columns.")
        # Compare only the requested random and masked encoders.
        wanted = df[df.method.isin(["random_encoder", "span_masked_ssl"])]
        if wanted.empty or wanted.method.nunique() < 2:
            raise ValueError("Embedding CSV must contain both random_encoder and span_masked_ssl.")
        X = wanted[emb_cols].to_numpy()
        perplexity = min(30, max(2, (len(X) - 1) // 3))
        coordinates = TSNE(n_components=2, random_state=42, init="pca",
                           learning_rate="auto", perplexity=perplexity).fit_transform(X)
        wanted = wanted.copy()
        wanted["tsne_1"], wanted["tsne_2"] = coordinates[:, 0], coordinates[:, 1]
        fig, ax = plt.subplots(figsize=(8, 6))
        for method, group in wanted.groupby("method"):
            ax.scatter(group.tsne_1, group.tsne_2, s=10, alpha=.65, label=method)
        ax.set_title("USC-HAD embeddings: random vs span-masked encoder")
        ax.set_xlabel("t-SNE 1"); ax.set_ylabel("t-SNE 2")
        ax.legend()
        fig.tight_layout()
        fig.savefig(OUT / "uschad_tsne_random_vs_masked.png", dpi=220)
        plt.close(fig)
    else:
        print(f"[WARN] Missing {emb_path}; t-SNE not generated.")

if __name__ == "__main__":
    main()
