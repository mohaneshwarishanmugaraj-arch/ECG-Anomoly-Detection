"""
features.py
------------
Extracts a small, cheap-to-compute feature vector from a raw ECG window.

This mimics what a real TinyML model on a microcontroller (e.g. Arduino
Nano 33 BLE Sense, ESP32) would use: a handful of statistical/morphological
features rather than the full raw signal, because MCU RAM/CPU budgets are
tiny. This keeps the "edge model" genuinely lightweight.
"""

import numpy as np


FEATURE_NAMES = [
    "mean", "std", "min", "max", "range",
    "peak_amplitude", "peak_position_norm",
    "zero_crossings", "energy", "skewness",
]


def extract_features(window: np.ndarray) -> np.ndarray:
    w = window.astype(np.float64)
    mean = w.mean()
    std = w.std() + 1e-8
    mn, mx = w.min(), w.max()
    rng = mx - mn
    peak_idx = int(np.argmax(np.abs(w)))
    peak_amp = w[peak_idx]
    peak_pos_norm = peak_idx / len(w)
    zero_crossings = np.sum(np.diff(np.sign(w - mean)) != 0)
    energy = np.sum(w ** 2) / len(w)
    skewness = np.mean(((w - mean) / std) ** 3)

    return np.array([
        mean, std, mn, mx, rng,
        peak_amp, peak_pos_norm,
        zero_crossings, energy, skewness,
    ], dtype=np.float32)


def extract_features_batch(X: np.ndarray) -> np.ndarray:
    return np.vstack([extract_features(w) for w in X])
