"""
main.py
--------
One-command entry point: trains both models (if not already trained),
runs the IoT streaming demo, then runs the full hybrid-vs-cloud-only
evaluation with plots.

Usage:
    python3 main.py
"""

import os
from train_models import main as train_main
from iot_simulator import stream_demo
from evaluate import evaluate


def main():
    if not os.path.exists("models/edge_model.joblib"):
        print(">>> No trained models found, training now...\n")
        train_main()
    else:
        print(">>> Trained models found in ./models/, skipping training.\n")

    print("\n" + "=" * 62)
    print("LIVE IoT STREAMING DEMO")
    print("=" * 62 + "\n")
    stream_demo(n_beats=15, playback_delay=0.05)

    print("\n" + "=" * 62)
    print("FULL EVALUATION: HYBRID EDGE-CLOUD vs CLOUD-ONLY")
    print("=" * 62 + "\n")
    evaluate()


if __name__ == "__main__":
    main()
