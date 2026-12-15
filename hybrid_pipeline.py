"""
hybrid_pipeline.py
--------------------
Implements the Hybrid Edge-Cloud decision logic described in the PICO table:

    P: Delayed ECG diagnosis, cloud dependency, privacy concerns
    I: Hybrid Edge AI + TinyML + IoT
    C: Conventional (cloud-only) ECG monitoring
    O: High accuracy, low latency, secure monitoring

For every incoming ECG window (as if streamed from an IoT sensor node):

  1. EDGE STAGE (always runs, ~1ms, on-device, no data leaves the device)
     - extract lightweight features
     - lightweight model predicts class + confidence

  2. ROUTING DECISION
     - if edge confidence >= CONFIDENCE_THRESHOLD -> accept edge verdict
       (fast path: low latency, fully private, no network needed)
     - else -> forward the *raw window only* to the cloud model for a
       second opinion (slow path: higher accuracy, added network latency)

  3. CLOUD STAGE (only for uncertain cases)
     - heavier model gives the final verdict

This mirrors a real deployment: most beats are screened instantly on the
wearable itself; only ambiguous beats incur cloud latency, and privacy
exposure is minimized because only a minority of windows are ever
transmitted off-device.
"""

import time
import numpy as np
import joblib

from features import extract_features

CONFIDENCE_THRESHOLD = 0.90   # edge accepts its own verdict above this
EDGE_LATENCY_MS = 1.2         # simulated on-device inference latency
CLOUD_LATENCY_MS = (60, 140)  # simulated network round-trip + inference range


class HybridECGPipeline:
    def __init__(self, model_dir="models", confidence_threshold=CONFIDENCE_THRESHOLD, seed=7):
        self.edge_model = joblib.load(f"{model_dir}/edge_model.joblib")
        self.edge_scaler = joblib.load(f"{model_dir}/edge_scaler.joblib")
        self.cloud_model = joblib.load(f"{model_dir}/cloud_model.joblib")
        self.confidence_threshold = confidence_threshold
        self.rng = np.random.default_rng(seed)

    def _edge_infer(self, window: np.ndarray):
        feats = extract_features(window).reshape(1, -1)
        feats_s = self.edge_scaler.transform(feats)
        proba = self.edge_model.predict_proba(feats_s)[0]
        pred = int(np.argmax(proba))
        confidence = float(proba[pred])
        return pred, confidence

    def _cloud_infer(self, window: np.ndarray):
        proba = self.cloud_model.predict_proba(window.reshape(1, -1))[0]
        pred = int(np.argmax(proba))
        confidence = float(proba[pred])
        return pred, confidence

    def process(self, window: np.ndarray) -> dict:
        """Run one ECG window through the hybrid pipeline. Returns a result dict."""
        edge_pred, edge_conf = self._edge_infer(window)
        edge_time = EDGE_LATENCY_MS  # simulated fixed on-device cost

        if edge_conf >= self.confidence_threshold:
            # FAST PATH: trust the edge, no data ever leaves the device
            return {
                "final_prediction": edge_pred,
                "route": "edge_only",
                "edge_prediction": edge_pred,
                "edge_confidence": edge_conf,
                "cloud_prediction": None,
                "cloud_confidence": None,
                "latency_ms": edge_time,
                "data_transmitted": False,
            }

        # SLOW PATH: edge is unsure -> escalate to cloud for a second opinion
        cloud_pred, cloud_conf = self._cloud_infer(window)
        cloud_time = self.rng.uniform(*CLOUD_LATENCY_MS)
        total_latency = edge_time + cloud_time

        return {
            "final_prediction": cloud_pred,
            "route": "edge_to_cloud",
            "edge_prediction": edge_pred,
            "edge_confidence": edge_conf,
            "cloud_prediction": cloud_pred,
            "cloud_confidence": cloud_conf,
            "latency_ms": total_latency,
            "data_transmitted": True,
        }

    def process_batch(self, X: np.ndarray) -> list:
        return [self.process(w) for w in X]


if __name__ == "__main__":
    from data_generator import generate_dataset

    pipeline = HybridECGPipeline()
    X, y, meta = generate_dataset(20, seed=123)

    for i in range(20):
        result = pipeline.process(X[i])
        print(f"[{i:02d}] true={y[i]} pred={result['final_prediction']} "
              f"route={result['route']:14s} latency={result['latency_ms']:.1f}ms "
              f"edge_conf={result['edge_confidence']:.2f}")
