"""
image_ecg_reader.py
---------------------
Extracts a 1-D ECG waveform signal from an image of an ECG strip (a photo
or scan), then segments it into individual beat windows the hybrid
pipeline can classify.

APPROACH (heuristic, works best on a clear, reasonably high-contrast strip
with the trace darker than the background/grid):
  1. Grayscale + Otsu threshold to isolate the darkest pixels (the trace).
  2. For each image column, take the pixel-row of the trace -> one y-value
     per x-position. This turns the 2D image into a 1D signal.
  3. Interpolate any columns where no trace pixel was found.
  4. Invert (image y grows downward, ECG amplitude should grow upward) and
     normalize amplitude to roughly match the scale the models were trained
     on.
  5. Detect individual heartbeats (R-peaks) in the extracted signal and cut
     out a fixed-length window (WINDOW_LEN=200 samples) around each one,
     matching the format data_generator.py produces.

This is a heuristic signal-recovery step, not a clinical-grade digitizer —
accuracy depends heavily on image quality, contrast, and grid clutter.
"""

import numpy as np
import cv2
from scipy.signal import find_peaks

from data_generator import WINDOW_LEN

TARGET_STD = 0.215  # calibrated to match the per-beat std of the synthetic training data

# The classifiers were trained on synthetic data that includes realistic sensor
# noise (see data_generator.py). A trace recovered from an image is much
# smoother (thresholding + column-averaging removes fine noise texture), which
# shifts noise-sensitive features (zero-crossings, skewness) outside the range
# the models were calibrated on. To keep the two domains comparable, we add a
# small amount of calibrated synthetic noise back in after extraction — this
# is a domain-adaptation step, not an attempt to fabricate signal.
CALIBRATION_NOISE_STD = 0.05


def extract_trace_from_image(image_path: str) -> np.ndarray:
    """Returns a 1D float array: the extracted ECG trace, one value per image column."""
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image at '{image_path}'. "
                          f"Make sure it's a valid image file (png/jpg).")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    # Isolate the darkest pixels (the trace line) via Otsu thresholding.
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    ys = np.full(w, np.nan)
    for x in range(w):
        rows = np.nonzero(thresh[:, x])[0]
        if len(rows) > 0:
            ys[x] = rows.mean()  # average row if the line has some thickness

    valid = ~np.isnan(ys)
    if valid.sum() < w * 0.3:
        raise ValueError(
            "Could not detect a clear ECG trace in this image. Try a higher-contrast, "
            "less cluttered image (ideally just the waveform on a light background)."
        )
    ys = np.interp(np.arange(w), np.flatnonzero(valid), ys[valid])

    # Invert vertically (image rows increase downward) and center.
    signal = -(ys - ys.mean())

    # Normalize amplitude ONCE, globally, to roughly match the training
    # data's scale. Deliberately NOT done per-beat later: a per-beat
    # mean/std renormalization would erase real differences between beats
    # (e.g. ST-elevation raises a beat's average level relative to its
    # neighbors) that the classifier actually relies on.
    signal = signal / (signal.std() + 1e-8) * TARGET_STD

    return signal.astype(np.float32)


def segment_beats(signal: np.ndarray, window_len: int = WINDOW_LEN,
                   add_calibration_noise: bool = True, seed: int = 0):
    """
    Detects individual heartbeats (R-peaks) in the extracted trace and cuts
    a fixed-length window around each one.

    Returns
    -------
    beats : list of (window_len,) float32 arrays, ready for the hybrid pipeline
    peak_indices : list of int, the R-peak sample index (in `signal`) for each beat
    """
    if len(signal) < window_len:
        raise ValueError(
            f"Extracted trace is only {len(signal)} samples long; need at least "
            f"{window_len}. Try a wider/longer ECG strip image."
        )

    min_distance = max(window_len // 3, 20)
    # require peaks to be near the strongest deflections (the R-waves), not
    # smaller P/T-wave bumps, by thresholding on height relative to the max
    height_threshold = 0.5 * signal.max()
    peaks, _ = find_peaks(
        signal, distance=min_distance,
        prominence=signal.std() * 0.8,
        height=height_threshold,
    )

    rng = np.random.default_rng(seed)
    beats = []
    kept_peaks = []
    half = window_len // 2
    for p in peaks:
        start = p - half
        end = start + window_len
        if start < 0 or end > len(signal):
            continue
        beat = signal[start:end].copy()
        # NOTE: no per-beat re-centering/rescaling here on purpose — the
        # trace was already normalized globally in extract_trace_from_image.
        # Re-centering each beat to zero mean would destroy the very signal
        # (relative baseline shifts like ST-elevation) the classifier needs.
        if add_calibration_noise:
            beat = beat + rng.normal(0, CALIBRATION_NOISE_STD, size=beat.shape)
        beats.append(beat.astype(np.float32))
        kept_peaks.append(int(p))

    if not beats:
        raise ValueError(
            "Detected a trace but couldn't isolate individual beats. Try an image "
            "showing at least 2-3 full heartbeats."
        )

    return beats, kept_peaks
