# Hybrid Edge–Cloud AI Framework for Real-Time ECG Anomaly Detection using TinyML and IoT

A working Python implementation of the framework described in the project's PICO table.

| PICO Element | This project |
|---|---|
| **P – Problem** | Delayed ECG diagnosis, cloud dependency, privacy concerns |
| **I – Intervention** | Hybrid Edge AI + TinyML + IoT — a lightweight on-device model screens every beat; only uncertain cases are escalated to a cloud model |
| **C – Comparison** | Conventional cloud-only monitoring — every beat sent to the cloud |
| **O – Outcome** | High accuracy, low latency, secure (privacy-preserving) monitoring |
| **SDG Goals** | 3 (Good Health), 9 (Industry, Innovation, Infrastructure), 10 (Reduced Inequalities) |
| **Application** | Healthcare |

## What it does

Real hospital ECG datasets (e.g. MIT-BIH on PhysioNet) require network access this
sandbox doesn't have, so `data_generator.py` synthesizes realistic ECG beats —
normal sinus rhythm plus four anomaly types (PVC, ST-elevation, motion
artifact, tachycardia) with randomized severity and sensor noise, mimicking a
wearable IoT device's output. Swap in `wfdb.rdrecord(...)` from the `wfdb`
package to plug in real MIT-BIH data — the rest of the pipeline is unchanged.

The system then implements the actual **hybrid decision logic**:

```
IoT sensor → [EDGE MODEL, on-device, ~1ms]
                    │
        confident?──┼── yes → return verdict (no data ever leaves device)
                    │
                    └── no  → send raw window to [CLOUD MODEL] → return verdict
```

- **Edge model**: Logistic Regression on 10 hand-crafted statistical
  features (mean, std, peak amplitude, zero-crossings, skewness, etc.) —
  representative of a quantized TinyML model that would run on a
  microcontroller (Arduino Nano 33 BLE Sense, ESP32).
- **Cloud model**: Random Forest (200 trees) on the full raw waveform —
  representative of a heavier model that only needs to run occasionally.

## Project structure

```
data_generator.py     Synthetic ECG signal generator (IoT sensor simulation)
features.py           Lightweight feature extraction (TinyML-style)
train_models.py       Trains and saves the edge model + cloud model
hybrid_pipeline.py    The core edge→cloud routing logic
iot_simulator.py      Live console demo of streaming beats through the pipeline
evaluate.py           Hybrid vs. cloud-only comparison + plots
image_ecg_reader.py   Extracts an ECG waveform from an image (photo/scan)
risk_assessment.py    ST-segment based heart-attack-risk heuristic
analyze_image.py      Full pipeline: image -> beats -> prediction -> risk report
make_sample_images.py Generates test ECG strip images (no real photo needed)
main.py               Runs the core demo (train + stream + evaluate) end-to-end
requirements.txt
```

## Running it

```bash
pip install -r requirements.txt
python3 main.py
```

This will: train both models (first run only), stream 15 simulated beats
through the pipeline live, then run a 1,000-beat evaluation producing:

- `results/comparison.png` — accuracy / latency / % data transmitted, hybrid vs. cloud-only
- `results/confusion_matrices.png` — confusion matrices for both approaches

You can also run each stage independently:

```bash
python3 train_models.py     # train + save edge_model.joblib, cloud_model.joblib
python3 iot_simulator.py    # live streaming demo
python3 evaluate.py         # full evaluation + plots
```

## Typical results

On a 1,000-beat synthetic test set (25% anomaly rate):

| Metric | Hybrid Edge-Cloud | Cloud-Only |
|---|---|---|
| Accuracy | ~98% | ~98% |
| Avg. latency per beat | ~16 ms | ~101 ms |
| % raw ECG data transmitted | ~15% | 100% |

The hybrid approach matches cloud-only accuracy while cutting average
latency by roughly **84%** and reducing the amount of raw physiological
data ever leaving the device by roughly **85%** — directly addressing the
Outcome column of the PICO table (accuracy, latency, privacy/security).

## NEW: Analyze an ECG image directly

You can now hand the system a photo, scan, or screenshot of an ECG strip and
get a full readout — extracted waveform, per-beat prediction, confidence,
processing latency, and a heart-attack-risk indicator:

```bash
python3 analyze_image.py path/to/your_ecg_image.png
```

**What it does, step by step:**

1. **`image_ecg_reader.py`** — converts the image to grayscale, isolates the
   dark trace line with Otsu thresholding, and reads off one amplitude value
   per image column, turning the picture back into a 1-D signal. It then
   detects individual heartbeats (R-peaks) and cuts out a fixed-length
   window around each one — the same format the models were trained on. A
   small amount of calibrated noise is added back in, because a recovered
   image trace is much smoother than a real noisy sensor signal, and the
   classifiers were trained expecting that noise texture (this is a
   documented domain-adaptation step, not fabricated signal).
2. Each beat is run through the same **`HybridECGPipeline`** used everywhere
   else in this project — edge model first, escalating to the cloud model
   only when the edge model is unsure.
3. **`risk_assessment.py`** — adds a heart-attack-risk indicator per beat by
   checking the ST segment (the region right after the QRS spike) for
   elevation, which is the classic ECG sign of a STEMI (the most serious
   type of heart attack):
   - **HIGH** — anomaly detected *and* ST-segment elevation present
   - **MODERATE** — anomaly detected, but no ST-elevation pattern (could be
     an arrhythmia, artifact, etc. instead)
   - **LOW** — beat looks like normal sinus rhythm

**Example output** (run on a generated test strip with an ST-elevation beat):

```
Beat  Verdict   Confidence  Route           Latency(ms)  Risk
-----------------------------------------------------------------
0     NORMAL    95.5%       edge_to_cloud   111.2        LOW
1     NORMAL    81.3%       edge_to_cloud   133.0        LOW
2     ANOMALY   91.7%       edge_only       1.2          HIGH
3     NORMAL    84.8%       edge_to_cloud   123.3        LOW
4     NORMAL    98.1%       edge_only       1.2          LOW
5     NORMAL    97.1%       edge_to_cloud   79.2         LOW

OVERALL SUMMARY
Beats analyzed:              6
Beats flagged anomalous:     1 (16.7%)
Average model confidence:    91.4%
Average latency per beat:    74.8 ms
% beats escalated to cloud:  66.7%
Overall heart-attack risk indicator: HIGH
```

It also saves an annotated plot (`results/<image_name>_analysis.png`) with
each detected beat color-coded green/yellow/red by risk level.

Generate your own test images (no real ECG photo needed) with:
```bash
python3 make_sample_images.py   # writes sample_normal.png, sample_st_elevation.png, sample_pvc.png
```

**On "accuracy" for a real uploaded image:** a real photo has no ground-truth
label — we don't independently know if the person actually had a heart
attack — so true classification *accuracy* can't be computed the way
`evaluate.py` reports it on labeled synthetic test data. What you get
instead, per beat, is the model's own **confidence score**, plus latency and
routing — the same Outcome metrics (accuracy proxy, latency, privacy) from
the PICO table, applied as far as a single unlabeled image allows.

**Image quality matters.** This uses classic image-processing (thresholding +
column-scanning), not a deep-learning digitizer, so it works best on a
clear, high-contrast trace on a plain background (a clean scan or a
screenshot of a plotted waveform) showing at least 2–3 full beats. Heavy
glare, multiple overlapping leads, or a grid similar in color to the trace
will degrade extraction quality.

> **This is a research/educational prototype, not a diagnostic tool.** It
> does not replace a cardiologist reading a real 12-lead ECG together with
> symptoms and bloodwork. If you or someone else may be having a heart
> attack (chest pain, shortness of breath, pain radiating to the arm or
> jaw, cold sweat, etc.), call emergency services immediately — do not
> rely on this tool.

## Extending toward a real deployment

- Replace `data_generator.py` with real MIT-BIH / PTB-XL data via `wfdb`.
- Convert `edge_model` to a true quantized model with `tensorflow-lite-micro`
  or `micromlgen`/`emlearn` and flash it to an actual microcontroller.
- Replace the simulated cloud call in `hybrid_pipeline.py`'s `_cloud_infer`
  with a real HTTPS/MQTT call to a hosted inference endpoint.
- Add TLS/encryption on the edge→cloud channel to formalize the "secure
  monitoring" outcome claim.
