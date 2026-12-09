"""q2: what changes in the shape of a heartbeat between under-40s and people 70+? sami-trop.
run from the paper folder: uv run python -m questions.q2_beat_shape"""
import h5py
import matplotlib
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt
from scipy.stats import spearmanr

from questions.ecg import FS, LEADS, detect_r_peaks, save_answer, trim_padding
from repro import DATA, FIG, INK, PAPER_BG, style

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PRE, POST = 100, 180  # 250 ms before to 450 ms after each R peak


def median_beat(x: np.ndarray) -> np.ndarray | None:
    b, a = butter(2, [0.5 / (FS / 2), 40 / (FS / 2)], btype="band")
    x = trim_padding(x)
    if len(x) < 2000:
        return None
    x = filtfilt(b, a, x, axis=0)
    pk = detect_r_peaks(x[:, 1], FS)
    pk = pk[(pk >= PRE) & (pk <= len(x) - POST)]
    return np.median(np.stack([x[p - PRE:p + POST] for p in pk]), axis=0) if len(pk) >= 4 else None


def main() -> None:
    st = pd.read_csv(DATA / "samitrop" / "exams.csv")
    beats, rows = {}, []
    with h5py.File(DATA / "samitrop" / "exams.hdf5") as f:
        for i, x in enumerate(f["tracings"]):
            b = median_beat(x)
            if b is None:
                continue
            beats[i] = b
            qrs = b[PRE - 24:PRE + 24]  # ±60 ms around R
            rows.append({"i": i, "age": st.age[i],
                         "qrs_height_all12": float(np.ptp(qrs, axis=0).sum()),
                         "qrs_height_II": float(np.ptp(qrs[:, 1])),
                         "qrs_height_V5": float(np.ptp(qrs[:, 10])),
                         "r_height_aVF": float(qrs[:, 5].max()),
                         "t_height_II": float(np.ptp(b[PRE + 60:PRE + 160, 1])),
                         "axis_deg": float(np.degrees(np.arctan2(qrs[:, 5].sum(), qrs[:, 0].sum())))})
    m = pd.DataFrame(rows)
    young, old = m[m.age < 40], m[m.age >= 70]
    out = {"n": int(len(m)), "n_under_40": int(len(young)), "n_70_plus": int(len(old))}
    for col in [c for c in m.columns if c not in ("i", "age")]:
        rho, p = spearmanr(m.age, m[col])
        out[col] = {"median_under_40": round(float(young[col].median()), 3),
                    "median_70_plus": round(float(old[col].median()), 3),
                    "spearman_with_age": round(float(rho), 3), "p": float(p)}
    save_answer("q2_beat_shape", out)
    print(out)

    t = (np.arange(-PRE, POST) / FS) * 1000
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), facecolor=PAPER_BG)
    avg_beats = {}
    for ax, li in zip(axes, [LEADS.index("II"), LEADS.index("aVF"), LEADS.index("V5")]):
        style(ax)
        for grp, ls, label in ((young, "-", "under 40"), (old, (0, (4, 2)), "70 and over")):
            avg = np.median(np.stack([beats[i][:, li] for i in grp.i]), axis=0)
            avg_beats[f"{LEADS[li]}_{label}_peak_near_r"] = round(float(avg[PRE - 12:PRE + 12].max()), 3)
            ax.plot(t, avg, color=INK, lw=1.2, ls=ls, label=f"{label} (n={len(grp)})")
        ax.set_title(f"lead {LEADS[li]}", fontsize=9, color=INK, loc="left")
        ax.set_xlabel("ms from the r peak", fontsize=8, color=INK)
    axes[0].legend(frameon=False, fontsize=7, labelcolor=INK)
    save_answer("q2_average_beat_figure", avg_beats)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(FIG / f"q2_beat_young_vs_old.{ext}", dpi=200, facecolor=PAPER_BG)


if __name__ == "__main__":
    main()
