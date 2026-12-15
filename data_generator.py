"""
data_generator.py
------------------
Simulates ECG waveforms as if streamed from a wearable IoT sensor node.

Since real hospital datasets (e.g. MIT-BIH on PhysioNet) require network
access this sandbox doesn't have, we synthesize physiologically plausible
ECG beats:
    - NORMAL   : regular sinus rhythm (P-QRS-T shape) + light sensor noise
    - ANOMALY  : one of several arrhythmia-like distortions:
                 (a) PVC-style wide/early beat
                 (b) ST-elevation
                 (c) high-frequency noise burst (motion artifact / lead-off)
                 (d) tachycardia (compressed RR interval)

Each anomaly has a random "severity" (0.35-1.0): low severity beats look
almost normal (hard cases -> should be escalated to the cloud model),
high severity beats are obvious (edge model alone should catch them).

Each sample is a fixed-length window (WINDOW_LEN points) labeled
0 = normal, 1 = anomaly.
"""

import numpy as np

WINDOW_LEN = 200          # samples per beat window (~0.56s at 360Hz)
FS = 360                  # sampling frequency (Hz), matches MIT-BIH convention


def _gaussian_bump(x, center, width, height):
    return height * np.exp(-((x - center) ** 2) / (2 * width ** 2))


def _make_normal_beat(x, rng, noise_level=0.06):
    """P-QRS-T complex built from three Gaussian bumps + baseline/sensor noise."""
    p = _gaussian_bump(x, 40, 6, 0.15)
    qrs = _gaussian_bump(x, 100, 4, 1.0) - _gaussian_bump(x, 92, 2, 0.25)
    t = _gaussian_bump(x, 150, 12, 0.3)
    noise = rng.normal(0, noise_level, size=x.shape)
    wander = _gaussian_bump(x, rng.uniform(0, 200), 60, rng.uniform(-0.05, 0.05))
    return p + qrs + t + noise + wander


def _make_anomaly_beat(x, rng, noise_level=0.06):
    kind = rng.choice(["pvc", "st_elevation", "artifact", "tachycardia"])
    severity = rng.uniform(0.35, 1.0)
    beat = _make_normal_beat(x, rng, noise_level=noise_level)

    if kind == "pvc":
        beat = beat - severity * _gaussian_bump(x, 100, 4, 1.0)
        beat = beat + _gaussian_bump(x, 90, 10, 1.6 * severity)
    elif kind == "st_elevation":
        beat = beat + _gaussian_bump(x, 125, 15, 0.35 * severity)
    elif kind == "artifact":
        # kept well above the ambient noise range (0.04-0.16) so it stays
        # distinguishable from ordinary sensor/extraction noise
        burst = rng.normal(0, 0.25 + 0.35 * severity, size=x.shape)
        mask = (x > rng.uniform(20, 120))
        beat = beat + burst * mask
    elif kind == "tachycardia":
        beat = beat + _gaussian_bump(x, 60, 10, 0.3 * severity)

    return beat, kind, severity


def generate_dataset(n_samples=2000, anomaly_ratio=0.25, seed=42):
    """
    Returns
    -------
    X : (n_samples, WINDOW_LEN) float32 array of raw ECG windows
    y : (n_samples,) int array, 0=normal 1=anomaly
    meta : list of dicts {"kind": str, "severity": float} per sample
    """
    rng = np.random.default_rng(seed)
    x = np.linspace(0, WINDOW_LEN - 1, WINDOW_LEN)

    X = np.zeros((n_samples, WINDOW_LEN), dtype=np.float32)
    y = np.zeros(n_samples, dtype=int)
    meta = []

    n_anomaly = int(n_samples * anomaly_ratio)
    labels = np.array([1] * n_anomaly + [0] * (n_samples - n_anomaly))
    rng.shuffle(labels)

    for i, lab in enumerate(labels):
        # Domain randomization: vary the baseline sensor-noise level per
        # sample (wider than a single fixed value) so downstream models
        # learn to tolerate ordinary noisy conditions - including noise
        # picked up from imperfect signal-extraction pipelines (e.g. from
        # a photographed ECG image) - without mistaking it for a genuine
        # "artifact" anomaly.
        noise_level = rng.uniform(0.04, 0.16)
        if lab == 0:
            X[i] = _make_normal_beat(x, rng, noise_level=noise_level)
            meta.append({"kind": "normal", "severity": 0.0})
        else:
            beat, kind, severity = _make_anomaly_beat(x, rng, noise_level=noise_level)
            X[i] = beat
            meta.append({"kind": str(kind), "severity": float(severity)})
        y[i] = lab

    return X, y, meta


if __name__ == "__main__":
    X, y, meta = generate_dataset(10)
    print("X shape:", X.shape, "| anomaly count:", y.sum())
    print("subtypes:", [m["kind"] for m in meta])
