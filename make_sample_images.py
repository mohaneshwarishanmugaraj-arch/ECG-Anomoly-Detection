"""
make_sample_images.py
------------------------
Generates sample ECG "strip" images (multi-beat waveform plots saved as
PNG, similar to a photographed monitor screen or scanned printout) so
analyze_image.py can be tested end-to-end without needing a real photo.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data_generator import _make_normal_beat, _make_anomaly_beat, WINDOW_LEN


def make_strip(kind="normal", n_beats=5, seed=0, out_path="sample.png"):
    rng = np.random.default_rng(seed)
    x = np.linspace(0, WINDOW_LEN - 1, WINDOW_LEN)

    strip = []
    for _ in range(n_beats):
        if kind == "normal":
            beat = _make_normal_beat(x, rng)
        else:
            beat, k, sev = _make_anomaly_beat(x, rng)
            while k != kind:  # force the requested anomaly type
                beat, k, sev = _make_anomaly_beat(x, rng)
        strip.append(beat)
        strip.append(np.zeros(30))  # small gap between beats

    strip = np.concatenate(strip)

    fig, ax = plt.subplots(figsize=(12, 3))
    ax.plot(strip, color="black", linewidth=1.2)
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, facecolor="white")
    plt.close()
    print(f"Saved {out_path}")


if __name__ == "__main__":
    make_strip("normal", n_beats=6, seed=1, out_path="sample_normal.png")
    make_strip("st_elevation", n_beats=6, seed=2, out_path="sample_st_elevation.png")
    make_strip("pvc", n_beats=6, seed=3, out_path="sample_pvc.png")
