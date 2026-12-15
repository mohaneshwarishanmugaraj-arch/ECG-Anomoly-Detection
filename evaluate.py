"""
evaluate.py
-------------
Evaluates the Hybrid Edge-Cloud pipeline against a "conventional" cloud-only
baseline (every beat sent to the cloud model, per the PICO Comparison arm),
and reports the Outcome metrics: accuracy, latency, and data-transmission
(privacy) footprint.

Produces:
  - console summary table
  - results/comparison.png  (accuracy vs latency vs privacy bar charts)
  - results/confusion_matrices.png
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

from data_generator import generate_dataset
from hybrid_pipeline import HybridECGPipeline, CLOUD_LATENCY_MS

RESULTS_DIR = "results"


def evaluate():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    pipeline = HybridECGPipeline()

    X, y, meta = generate_dataset(n_samples=1000, anomaly_ratio=0.25, seed=2024)

    results = pipeline.process_batch(X)
    hybrid_preds = np.array([r["final_prediction"] for r in results])
    hybrid_latencies = np.array([r["latency_ms"] for r in results])
    transmitted = np.array([r["data_transmitted"] for r in results])

    # ---- Conventional cloud-only baseline: every window goes to the cloud ----
    rng = np.random.default_rng(0)
    cloud_only_preds = pipeline.cloud_model.predict(X)
    cloud_only_latencies = rng.uniform(*CLOUD_LATENCY_MS, size=len(X))  # every beat pays network cost

    # ---------------- Metrics ----------------
    hybrid_acc = accuracy_score(y, hybrid_preds)
    hybrid_f1 = f1_score(y, hybrid_preds)
    cloud_acc = accuracy_score(y, cloud_only_preds)
    cloud_f1 = f1_score(y, cloud_only_preds)

    hybrid_avg_latency = hybrid_latencies.mean()
    cloud_avg_latency = cloud_only_latencies.mean()

    pct_transmitted_hybrid = transmitted.mean() * 100
    pct_transmitted_cloud_only = 100.0

    print("=" * 62)
    print(f"{'Metric':30s}{'Hybrid Edge-Cloud':18s}{'Cloud-Only (baseline)':20s}")
    print("-" * 62)
    print(f"{'Accuracy':30s}{hybrid_acc:<18.3f}{cloud_acc:<20.3f}")
    print(f"{'F1 score':30s}{hybrid_f1:<18.3f}{cloud_f1:<20.3f}")
    print(f"{'Avg latency (ms)':30s}{hybrid_avg_latency:<18.1f}{cloud_avg_latency:<20.1f}")
    print(f"{'% raw data transmitted':30s}{pct_transmitted_hybrid:<18.1f}{pct_transmitted_cloud_only:<20.1f}")
    print("=" * 62)
    print(f"\nOf {len(X)} beats: {int(transmitted.sum())} were escalated to the cloud "
          f"({pct_transmitted_hybrid:.1f}%); the rest ({100 - pct_transmitted_hybrid:.1f}%) "
          f"never left the device.")
    print(f"Latency reduction vs cloud-only: "
          f"{(1 - hybrid_avg_latency / cloud_avg_latency) * 100:.1f}%")

    # ---------------- Plots ----------------
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    axes[0].bar(["Hybrid", "Cloud-only"], [hybrid_acc, cloud_acc], color=["#2e7d32", "#9e9e9e"])
    axes[0].set_title("Accuracy")
    axes[0].set_ylim(0, 1.05)
    for i, v in enumerate([hybrid_acc, cloud_acc]):
        axes[0].text(i, v + 0.02, f"{v:.3f}", ha="center")

    axes[1].bar(["Hybrid", "Cloud-only"], [hybrid_avg_latency, cloud_avg_latency],
                color=["#1565c0", "#9e9e9e"])
    axes[1].set_title("Average Latency (ms)")
    for i, v in enumerate([hybrid_avg_latency, cloud_avg_latency]):
        axes[1].text(i, v + 1, f"{v:.1f}", ha="center")

    axes[2].bar(["Hybrid", "Cloud-only"], [pct_transmitted_hybrid, pct_transmitted_cloud_only],
                color=["#c62828", "#9e9e9e"])
    axes[2].set_title("% of Raw ECG Data Transmitted\n(privacy exposure)")
    axes[2].set_ylim(0, 105)
    for i, v in enumerate([pct_transmitted_hybrid, pct_transmitted_cloud_only]):
        axes[2].text(i, v + 2, f"{v:.1f}%", ha="center")

    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/comparison.png", dpi=150)
    plt.close()

    # Confusion matrices
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, preds, title in [
        (axes[0], hybrid_preds, "Hybrid Edge-Cloud"),
        (axes[1], cloud_only_preds, "Cloud-Only Baseline"),
    ]:
        cm = confusion_matrix(y, preds)
        ax.imshow(cm, cmap="Blues")
        ax.set_title(title)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Normal", "Anomaly"])
        ax.set_yticks([0, 1]); ax.set_yticklabels(["Normal", "Anomaly"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        for r in range(2):
            for c in range(2):
                ax.text(c, r, str(cm[r, c]), ha="center", va="center",
                        color="white" if cm[r, c] > cm.max() / 2 else "black")
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/confusion_matrices.png", dpi=150)
    plt.close()

    print(f"\nPlots saved to ./{RESULTS_DIR}/comparison.png and ./{RESULTS_DIR}/confusion_matrices.png")


if __name__ == "__main__":
    evaluate()
