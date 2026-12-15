"""
Small local web backend and browser UI for the ECG hybrid edge-cloud demo.
Uses only the Python standard library for the HTTP server.
"""

import json
import os
import sys
import urllib.parse
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from analyze_image import analyze
from data_generator import generate_dataset
from hybrid_pipeline import HybridECGPipeline, CLOUD_LATENCY_MS

HOST = "127.0.0.1"
PORT = 5050
ROOT = os.path.dirname(os.path.abspath(__file__))
FRONTEND_DIR = os.path.join(ROOT, "frontend")


class ECGHandler(BaseHTTPRequestHandler):
    server_version = "ECGDashboard/1.0"

    def _json(self, status, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _body_json(self):
        length = int(self.headers.get("Content-Length", "0"))
        if not length:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path == "/":
            self._serve_file(os.path.join(FRONTEND_DIR, "index.html"), "text/html; charset=utf-8")
            return
        if path == "/api/samples":
            samples = [name for name in os.listdir(ROOT)
                       if name.startswith("sample_") and name.lower().endswith((".png", ".jpg", ".jpeg"))]
            self._json(200, {"samples": sorted(samples)})
            return
        if path == "/api/evaluate":
            try:
                self._json(200, evaluate_payload())
            except Exception as exc:
                self._json(500, {"error": str(exc)})
            return
        if path == "/api/analyze":
            image_name = urllib.parse.parse_qs(parsed.query).get("image", [""])[0]
            if not image_name:
                self._json(400, {"error": "Missing image parameter"})
                return
            safe_name = os.path.basename(image_name)
            image_path = os.path.join(ROOT, safe_name)
            if not os.path.isfile(image_path):
                self._json(404, {"error": "Sample ECG image not found"})
                return
            try:
                per_beat = analyze(image_path)
                payload = image_payload(per_beat, safe_name)
                self._json(200, payload)
            except Exception as exc:
                self._json(500, {"error": str(exc)})
            return

        if path.startswith("/results/"):
            filename = os.path.basename(path)
            self._serve_file(os.path.join(ROOT, "results", filename), "image/png")
            return

        if path.startswith("/uploads/"):
            filename = os.path.basename(path)
            extension = os.path.splitext(filename)[1].lower()
            content_type = "image/jpeg" if extension in (".jpg", ".jpeg") else "image/png"
            self._serve_file(os.path.join(ROOT, "uploads", filename), content_type)
            return

        self._json(404, {"error": "Not found"})

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/api/upload":
            try:
                upload_name = self._save_upload()
                image_path = os.path.join(ROOT, "uploads", upload_name)
                per_beat = analyze(image_path, out_prefix=os.path.splitext(upload_name)[0])
                self._json(200, image_payload(per_beat, upload_name))
            except Exception as exc:
                self._json(400, {"error": str(exc)})
            return

        if parsed.path == "/api/stream":
            try:
                body = self._body_json()
                count = max(1, min(int(body.get("count", 15)), 50))
                self._json(200, stream_payload(count))
            except Exception as exc:
                self._json(400, {"error": str(exc)})
            return
        self._json(404, {"error": "Not found"})

    def _save_upload(self):
        content_type = self.headers.get("Content-Type", "")
        if "multipart/form-data" not in content_type:
            raise ValueError("Expected a multipart image upload")

        boundary = content_type.split("boundary=", 1)[1].strip().strip('"')
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            raise ValueError("Upload is empty")
        if length > 10 * 1024 * 1024:
            raise ValueError("Image must be smaller than 10 MB")

        body = self.rfile.read(length)
        marker = ("--" + boundary).encode("utf-8")
        for section in body.split(marker):
            if b"Content-Disposition" not in section:
                continue
            header_blob, separator, file_bytes = section.partition(b"\r\n\r\n")
            if not separator:
                continue
            file_bytes = file_bytes.rstrip(b"\r\n")
            header_text = header_blob.decode("utf-8", errors="ignore")
            if "filename=" not in header_text:
                continue

            original_name = header_text.split("filename=", 1)[1].split("\r\n", 1)[0].strip().strip('"')
            extension = os.path.splitext(original_name)[1].lower()
            if extension not in (".png", ".jpg", ".jpeg"):
                raise ValueError("Only PNG, JPG, and JPEG ECG images are supported")

            upload_dir = os.path.join(ROOT, "uploads")
            os.makedirs(upload_dir, exist_ok=True)
            upload_name = f"ecg_{uuid.uuid4().hex[:10]}{extension}"
            with open(os.path.join(upload_dir, upload_name), "wb") as handle:
                handle.write(file_bytes)
            return upload_name

        raise ValueError("No image file found in upload")

    def _serve_file(self, path, content_type):
        if not os.path.isfile(path):
            self._json(404, {"error": "File not found"})
            return
        with open(path, "rb") as handle:
            body = handle.read()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        sys.stderr.write("%s - - [%s] %s\n" % (
            self.address_string(),
            self.log_date_time_string(),
            format % args,
        ))


def stream_payload(count):
    pipeline = HybridECGPipeline()
    X, y, meta = generate_dataset(count, anomaly_ratio=0.30, seed=99)
    beats = []
    transmitted = 0

    for index in range(count):
        result = pipeline.process(X[index])
        transmitted += int(result["data_transmitted"])
        beats.append({
            "index": index,
            "verdict": "ANOMALY" if result["final_prediction"] == 1 else "NORMAL",
            "true_label": "ANOMALY" if y[index] == 1 else "NORMAL",
            "route": "EDGE" if result["route"] == "edge_only" else "EDGE -> CLOUD",
            "latency_ms": round(result["latency_ms"], 1),
            "data_transmitted": result["data_transmitted"],
            "kind": meta[index]["kind"] if y[index] == 1 else "sinus",
        })

    return {
        "beats": beats,
        "transmitted_count": transmitted,
        "transmitted_percent": round(transmitted / count * 100, 1),
    }


def evaluate_payload():
    pipeline = HybridECGPipeline()
    X, y, meta = generate_dataset(n_samples=1000, anomaly_ratio=0.25, seed=2024)
    results = pipeline.process_batch(X)

    hybrid_preds = np.array([item["final_prediction"] for item in results])
    hybrid_latencies = np.array([item["latency_ms"] for item in results])
    transmitted = np.array([item["data_transmitted"] for item in results])

    rng = np.random.default_rng(0)
    cloud_preds = pipeline.cloud_model.predict(X)
    cloud_latencies = rng.uniform(*CLOUD_LATENCY_MS, size=len(X))

    hybrid_accuracy = float(accuracy_score(y, hybrid_preds))
    cloud_accuracy = float(accuracy_score(y, cloud_preds))
    hybrid_f1 = float(f1_score(y, hybrid_preds))
    cloud_f1 = float(f1_score(y, cloud_preds))
    hybrid_latency = float(hybrid_latencies.mean())
    cloud_latency = float(cloud_latencies.mean())
    transmitted_percent = float(transmitted.mean() * 100)

    return {
        "sample_count": len(X),
        "escalated_count": int(transmitted.sum()),
        "hybrid": {
            "accuracy": hybrid_accuracy,
            "f1": hybrid_f1,
            "latency_ms": hybrid_latency,
            "transmitted_percent": transmitted_percent,
        },
        "cloud": {
            "accuracy": cloud_accuracy,
            "f1": cloud_f1,
            "latency_ms": cloud_latency,
            "transmitted_percent": 100.0,
        },
        "latency_reduction_percent": round((1 - hybrid_latency / cloud_latency) * 100, 1),
    }


def image_payload(per_beat, safe_name):
    if not per_beat:
        return {
            "image": safe_name,
            "processing": [
                "Image received and validated",
                "ECG trace extraction attempted",
                "No valid heartbeats detected",
            ],
            "beats": [],
            "summary": {"beats": 0, "anomaly_count": 0, "anomaly_percent": 0,
                        "average_confidence": 0, "average_latency_ms": 0,
                        "cloud_percent": 0, "overall_risk": "LOW"},
            "plot": None,
        }

    labels = {0: "NORMAL", 1: "ANOMALY"}
    beats = []
    for item in per_beat:
        confidence = item["cloud_confidence"] if item["cloud_confidence"] is not None else item["edge_confidence"]
        beats.append({
            "index": item["beat_index"],
            "verdict": labels[item["final_prediction"]],
            "confidence_percent": round(confidence * 100, 1),
            "route": "EDGE" if item["route"] == "edge_only" else "EDGE -> CLOUD",
            "latency_ms": round(item["latency_ms"], 1),
            "risk": item["risk_level"],
        })

    anomaly_count = sum(item["final_prediction"] for item in per_beat)
    confidences = [item["cloud_confidence"] or item["edge_confidence"] for item in per_beat]
    risks = [item["risk_level"] for item in per_beat]
    overall_risk = "HIGH" if "HIGH" in risks else ("MODERATE" if "MODERATE" in risks else "LOW")

    return {
        "image": safe_name,
        "processing": [
            "Image received and validated",
            "ECG trace extracted",
            f"{len(per_beat)} heartbeats segmented",
            "Hybrid edge-cloud inference completed",
            "ST-segment risk and annotated plot generated",
        ],
        "beats": beats,
        "summary": {
            "beats": len(per_beat),
            "anomaly_count": anomaly_count,
            "anomaly_percent": round(anomaly_count / len(per_beat) * 100, 1),
            "average_confidence": round(float(np.mean(confidences) * 100), 1),
            "average_latency_ms": round(float(np.mean([item["latency_ms"] for item in per_beat])), 1),
            "cloud_percent": round(float(np.mean([item["data_transmitted"] for item in per_beat]) * 100), 1),
            "overall_risk": overall_risk,
        },
        "plot": safe_name.rsplit(".", 1)[0] + "_analysis.png",
    }


def main():
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "uploads"), exist_ok=True)
    server = ThreadingHTTPServer((HOST, PORT), ECGHandler)
    print("ECG dashboard running at http://127.0.0.1:5050")
    server.serve_forever()


if __name__ == "__main__":
    main()
