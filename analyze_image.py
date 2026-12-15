"""
analyze_image.py
-------------------
Given a path to an ECG image (photo/scan/screenshot of an ECG strip),
this script:

  1. Extracts the waveform trace from the image (image_ecg_reader.py)
  2. Segments it into individual heartbeats
  3. Runs each beat through the same Hybrid Edge-Cloud pipeline used
     throughout this project (hybrid_pipeline.py)
  4. Adds a heart-attack-risk indicator per beat (risk_assessment.py)
  5. Prints a per-beat + overall summary (prediction, confidence, latency,
     route, risk level)
  6. Saves an annotated plot: the extracted trace with each detected beat
     color-coded by verdict

Usage:
    python3 analyze_image.py path/to/ecg_image.png

NOTE ON "ACCURACY": for a real uploaded image there is no ground-truth
label (we don't know if the patient truly had a heart attack), so we
cannot report classification accuracy the way evaluate.py does on
labeled test data. What IS reported per beat is the model's own
CONFIDENCE in its prediction, plus the processing latency and routing
decision (edge-only vs. edge-to-cloud) — matching the Outcome metrics
from the PICO table (accuracy proxy, latency, privacy) as far as a
single unlabeled sample allows.

*** This tool is a research/educational prototype. It does NOT diagnose
heart attacks or any medical condition. Always consult a qualified
clinician for real ECG interpretation. ***
"""

import sys
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from image_ecg_reader import extract_trace_from_image, segment_beats
from hybrid_pipeline import HybridECGPipeline
from risk_assessment import assess_heart_attack_risk

RESULTS_DIR = "results"

RISK_COLOR = {"LOW": "#2e7d32", "MODERATE": "#f9a825", "HIGH": "#c62828"}


def analyze(image_path: str, out_prefix: str = None):
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_prefix = out_prefix or os.path.splitext(os.path.basename(image_path))[0]

    print(f"Reading ECG trace from: {image_path}")
    signal = extract_trace_from_image(image_path)
    beats, peak_indices = segment_beats(signal)
    print(f"Extracted {len(signal)}-sample trace, detected {len(beats)} beat(s).\n")

    pipeline = HybridECGPipeline()

    per_beat = []
    for i, beat in enumerate(beats):
        result = pipeline.process(beat)
        risk = assess_heart_attack_risk(beat, result["final_prediction"])
        per_beat.append({**result, **risk, "beat_index": i})

    # ---------------- Console report ----------------
    verdict_label = {0: "NORMAL", 1: "ANOMALY"}
    print(f"{'Beat':6s}{'Verdict':10s}{'Confidence':12s}{'Route':16s}"
          f"{'Latency(ms)':13s}{'Risk':10s}")
    print("-" * 67)
    for r in per_beat:
        conf = r["cloud_confidence"] if r["cloud_confidence"] is not None else r["edge_confidence"]
        print(f"{r['beat_index']:<6d}{verdict_label[r['final_prediction']]:<10s}"
              f"{conf * 100:<11.1f}%{r['route']:<16s}{r['latency_ms']:<13.1f}{r['risk_level']:<10s}")

    n_anomaly = sum(r["final_prediction"] for r in per_beat)
    avg_conf = np.mean([r["cloud_confidence"] or r["edge_confidence"] for r in per_beat]) * 100
    avg_latency = np.mean([r["latency_ms"] for r in per_beat])
    pct_to_cloud = np.mean([r["data_transmitted"] for r in per_beat]) * 100

    risk_levels = [r["risk_level"] for r in per_beat]
    overall_risk = "HIGH" if "HIGH" in risk_levels else ("MODERATE" if "MODERATE" in risk_levels else "LOW")

    print("\n" + "=" * 67)
    print("OVERALL SUMMARY")
    print("=" * 67)
    print(f"Beats analyzed:              {len(per_beat)}")
    print(f"Beats flagged anomalous:     {n_anomaly} ({n_anomaly / len(per_beat) * 100:.1f}%)")
    print(f"Average model confidence:    {avg_conf:.1f}%")
    print(f"Average latency per beat:    {avg_latency:.1f} ms")
    print(f"%% beats escalated to cloud:  {pct_to_cloud:.1f}%")
    print(f"Overall heart-attack risk indicator: {overall_risk}")
    print("=" * 67)
    print("\nReminder: this is a research prototype using heuristic ECG-image "
          "digitization and a synthetic-data-trained classifier. It is NOT a "
          "medical diagnosis. If you or someone else may be having a heart "
          "attack (chest pain, shortness of breath, pain radiating to the arm/"
          "jaw, etc.), call emergency services immediately rather than relying "
          "on this tool.")

    # ---------------- Annotated plot ----------------
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(signal, color="black", linewidth=0.8, label="Extracted ECG trace")
    for r, p_idx in zip(per_beat, peak_indices):
        color = RISK_COLOR[r["risk_level"]]
        ax.axvline(p_idx, color=color, alpha=0.3, linewidth=6)
        ax.plot(p_idx, signal[p_idx], "o", color=color, markersize=6)
        ax.annotate(r["risk_level"], (p_idx, signal[p_idx]),
                    textcoords="offset points", xytext=(0, 10),
                    fontsize=8, color=color, ha="center", weight="bold")
    ax.set_title(f"ECG Analysis: {os.path.basename(image_path)}  "
                 f"(overall risk indicator: {overall_risk})")
    ax.set_xlabel("Sample index")
    ax.set_ylabel("Extracted amplitude (a.u.)")
    ax.legend(loc="upper right")
    plt.tight_layout()
    out_path = f"{RESULTS_DIR}/{out_prefix}_analysis.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"\nAnnotated plot saved to: {out_path}")

    return per_beat


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python3 analyze_image.py path/to/ecg_image.png")
        sys.exit(1)
    analyze(sys.argv[1])
