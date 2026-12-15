"""
risk_assessment.py
---------------------
Adds a "heart attack likelihood" indicator on top of the normal/anomaly
classification, using the ST-segment — the flat region right after the
QRS spike — because ST-segment elevation is the classic ECG sign
clinicians look for in a STEMI (the most serious type of heart attack).

*** IMPORTANT — THIS IS A RESEARCH/EDUCATIONAL PROTOTYPE, NOT A DIAGNOSTIC
TOOL. It does not replace a cardiologist reading a real 12-lead ECG plus
symptoms, troponin bloodwork, etc. Never use this to rule a heart attack
in or out for a real person. ***

Heuristic logic:
  1. Find the beat's peak (the R-wave).
  2. Compare the average signal level in the "ST segment" window
     (shortly after the peak) against the baseline level just before the
     beat.
  3. Large positive deviation -> ST elevation -> flagged as higher risk,
     *if* the anomaly classifier also flagged the beat.
  4. Anomalous but no ST elevation -> flagged as moderate risk (could be
     an arrhythmia, artifact, or other non-ischemic issue instead).
  5. Not anomalous -> low risk.
"""

import numpy as np

ST_ELEVATION_THRESHOLD = 0.12  # calibrated against synthetic st_elevation severity range


def st_segment_elevation(beat: np.ndarray) -> float:
    """Returns a signed elevation score for the beat's ST segment vs. its baseline."""
    window_len = len(beat)
    r_idx = int(np.argmax(beat))

    baseline_end = max(r_idx - 5, 1)
    baseline = beat[:baseline_end].mean() if baseline_end > 0 else 0.0

    st_start = min(r_idx + 15, window_len - 1)
    st_end = min(r_idx + 45, window_len)
    if st_end <= st_start:
        return 0.0

    st_level = beat[st_start:st_end].mean()
    return float(st_level - baseline)


def assess_heart_attack_risk(beat: np.ndarray, anomaly_pred: int) -> dict:
    """
    Returns a dict with:
      risk_level        : "LOW" | "MODERATE" | "HIGH"
      st_elevation_score: float, the raw ST-segment deviation measured
      note              : plain-language explanation
    """
    elevation = st_segment_elevation(beat)

    if anomaly_pred == 1 and elevation >= ST_ELEVATION_THRESHOLD:
        risk_level = "HIGH"
        note = (f"Anomaly detected together with ST-segment elevation "
                 f"({elevation:+.3f}) — this combination resembles the classic "
                 f"ECG signature of a STEMI (heart attack). Seek urgent medical "
                 f"evaluation; this is not a diagnosis.")
    elif anomaly_pred == 1:
        risk_level = "MODERATE"
        note = (f"Anomalous beat morphology detected, but no significant "
                 f"ST-segment elevation ({elevation:+.3f}). Could indicate an "
                 f"arrhythmia, artifact, or other non-ischemic issue rather than "
                 f"a heart attack pattern specifically.")
    else:
        risk_level = "LOW"
        note = (f"Beat morphology and ST segment ({elevation:+.3f}) are "
                 f"consistent with a normal sinus rhythm.")

    return {
        "risk_level": risk_level,
        "st_elevation_score": elevation,
        "note": note,
    }
