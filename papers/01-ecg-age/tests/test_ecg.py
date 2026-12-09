import numpy as np

from questions.ecg import detect_r_peaks, heart_rate


def synthetic_ecg(bpm: float, fs: int = 400, seconds: float = 10.0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(int(fs * seconds)) / fs
    x = 0.02 * rng.standard_normal(len(t))
    for beat in np.arange(0.3, seconds - 0.3, 60 / bpm):
        x += np.exp(-((t - beat) ** 2) / (2 * 0.008 ** 2))  # narrow r spike
        x += 0.2 * np.exp(-((t - beat - 0.25) ** 2) / (2 * 0.04 ** 2))  # broad t wave
    return x


def test_detects_every_beat():
    x = synthetic_ecg(72)
    assert len(detect_r_peaks(x, 400)) == len(np.arange(0.3, 9.7, 60 / 72))


def test_heart_rate_from_synthetic():
    for bpm in (50, 72, 110):
        assert abs(heart_rate(synthetic_ecg(bpm), 400) - bpm) < 1.0
