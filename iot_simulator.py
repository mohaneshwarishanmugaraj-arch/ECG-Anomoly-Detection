"""
iot_simulator.py
------------------
Simulates a wearable IoT node streaming ECG beats one at a time to the
hybrid edge-cloud pipeline, as if reading live from an ADC-connected
ECG front-end (e.g. AD8232 sensor on an ESP32/Arduino).

Run this directly for a live console demo of the streaming behavior.
"""

import time
from data_generator import generate_dataset
from hybrid_pipeline import HybridECGPipeline

ALERT_LABEL = {0: "NORMAL", 1: "ANOMALY DETECTED"}


def stream_demo(n_beats=15, playback_delay=0.15):
    print("Booting IoT sensor node... connecting to hybrid pipeline...\n")
    pipeline = HybridECGPipeline()
    X, y, meta = generate_dataset(n_beats, anomaly_ratio=0.3, seed=99)

    for i in range(n_beats):
        result = pipeline.process(X[i])
        route_tag = "EDGE" if result["route"] == "edge_only" else "EDGE->CLOUD"
        alert = ALERT_LABEL[result["final_prediction"]]
        flag = "  <-- transmitted to cloud" if result["data_transmitted"] else ""

        print(f"[t={i:02d}] beat received | route={route_tag:11s} | "
              f"verdict={alert:18s} | latency={result['latency_ms']:6.1f}ms{flag}")

        if result["final_prediction"] == 1:
            print(f"          ALERT: possible {meta[i]['kind']} pattern "
                  f"(true label={'anomaly' if y[i] else 'normal'})")

        time.sleep(playback_delay)

    print("\nStream ended.")


if __name__ == "__main__":
    stream_demo()
