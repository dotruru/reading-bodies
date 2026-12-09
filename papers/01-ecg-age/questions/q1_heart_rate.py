"""q1: does your heart beat faster as you get older? resting heart rate vs age, sami-trop.
run from the paper folder: uv run python -m questions.q1_heart_rate"""
import h5py
import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from questions.ecg import FS, heart_rate, save_answer, trim_padding
from repro import DATA, FIG, INK, PAPER_BG, style

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BANDS = [(0, 40), (40, 50), (50, 60), (60, 70), (70, 120)]


def main() -> None:
    st = pd.read_csv(DATA / "samitrop" / "exams.csv")
    with h5py.File(DATA / "samitrop" / "exams.hdf5") as f:
        st["hr"] = [heart_rate(trim_padding(x)[:, 1], FS) for x in f["tracings"]]
    ok = st[(st.hr > 30) & (st.hr < 200)]
    r, p = pearsonr(ok.age, ok.hr)
    bands = {f"{lo}-{hi if hi < 120 else ''}": float(ok[(ok.age >= lo) & (ok.age < hi)].hr.median()) for lo, hi in BANDS}
    save_answer("q1_heart_rate", {"n": int(len(ok)), "r_with_age": round(float(r), 3), "p": float(p),
                                  "median_bpm_by_age": {k: round(v, 1) for k, v in bands.items()}})
    print(f"n={len(ok)} r={r:.2f} p={p:.2g}", {k: round(v, 1) for k, v in bands.items()})

    fig, ax = plt.subplots(figsize=(5, 3.6), facecolor=PAPER_BG)
    style(ax)
    ax.scatter(ok.age, ok.hr, s=3, alpha=0.3, color=INK, linewidths=0)
    mids = [(lo + min(hi, 95)) / 2 for lo, hi in BANDS]
    mids[0] = 32
    ax.plot(mids, list(bands.values()), color=INK, lw=1.5, marker="o", ms=4)
    ax.set_title(f"resting heart rate by age  ·  r {r:.2f}", fontsize=9, color=INK, loc="left")
    ax.set_xlabel("age (years)", fontsize=8, color=INK)
    ax.set_ylabel("beats per minute", fontsize=8, color=INK)
    ax.set_ylim(35, 130)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(FIG / f"q1_heart_rate_by_age.{ext}", dpi=200, facecolor=PAPER_BG)


if __name__ == "__main__":
    main()
