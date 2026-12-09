"""Small ECG helpers for the questions scripts: R-peak detection and median beats."""
import json
from pathlib import Path

import numpy as np
from scipy.signal import butter, filtfilt, find_peaks

FS = 400
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
HERE = Path(__file__).resolve().parent
ANSWERS = HERE / "answers.json"


def detect_r_peaks(lead: np.ndarray, fs: int = FS) -> np.ndarray:
    """R-peak sample indices: 5-15 Hz band-pass, square, peaks at least 300 ms apart,
    snapped to the largest |value| within ±50 ms."""
    b, a = butter(2, [5 / (fs / 2), 15 / (fs / 2)], btype="band")
    e = filtfilt(b, a, lead) ** 2
    peaks, _ = find_peaks(e, distance=int(0.3 * fs), height=0.3 * np.percentile(e, 99))
    w = int(0.05 * fs)
    snapped = [p - w + int(np.argmax(np.abs(lead[max(p - w, 0):p + w]))) if p >= w else p for p in peaks]
    return np.unique(np.asarray(snapped, dtype=int))


def heart_rate(lead: np.ndarray, fs: int = FS) -> float:
    """Beats per minute from the median R-R interval; nan if fewer than 4 beats."""
    pk = detect_r_peaks(lead, fs)
    return float(60 / np.median(np.diff(pk) / fs)) if len(pk) >= 4 else float("nan")


def trim_padding(x: np.ndarray) -> np.ndarray:
    """Drop the all-zero rows the dataset pads each 10 s recording with (to 4096 samples)."""
    live = np.where(np.abs(x).sum(axis=1) > 0)[0]
    return x[live[0]:live[-1] + 1] if len(live) else x[:0]


def save_answer(key: str, value: dict) -> None:
    data = json.loads(ANSWERS.read_text()) if ANSWERS.exists() else {}
    data[key] = value
    ANSWERS.write_text(json.dumps(data, indent=2) + "\n")


def limb_leads_from_i_ii(I: np.ndarray, II: np.ndarray) -> dict[str, np.ndarray]:
    """The other four limb leads from leads I and II (Einthoven and Goldberger).
    Only valid when I and II come from the same heartbeats, recorded at the same time."""
    return {"III": II - I, "aVR": -(I + II) / 2, "aVL": I - II / 2, "aVF": II - I / 2}
