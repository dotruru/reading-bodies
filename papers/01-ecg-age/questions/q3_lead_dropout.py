"""q3: which lead does the network need most? blank one lead at a time (set to 0), sami-trop.
run from the paper folder: uv run python -m questions.q3_lead_dropout"""
import h5py
import matplotlib
import numpy as np
import pandas as pd
import torch

from core import mae_and_r
from questions.ecg import LEADS, save_answer
from repro import DATA, FIG, INK, PAPER_BG, load_model, pick_device, style

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main() -> None:
    dev = pick_device("auto")
    model = load_model(dev)
    st = pd.read_csv(DATA / "samitrop" / "exams.csv")
    with h5py.File(DATA / "samitrop" / "exams.hdf5") as f:
        X = torch.tensor(f["tracings"][:], dtype=torch.float32).transpose(-1, -2)

    @torch.no_grad()
    def mae(x: torch.Tensor) -> float:
        pred = np.concatenate([model(x[i:i + 128].to(dev)).squeeze(-1).cpu().numpy() for i in range(0, len(x), 128)])
        return mae_and_r(pred, st.age)[0]

    base = mae(X)
    extra = {}
    for li, name in enumerate(LEADS):
        x = X.clone()
        x[:, li] = 0
        extra[name] = round(mae(x) - base, 3)
    only = {}
    for name in ("I", "aVF", "V5"):
        x = torch.zeros_like(X)
        x[:, LEADS.index(name)] = X[:, LEADS.index(name)]
        only[name] = round(mae(x), 2)
    # einthoven: the limb leads are views of three electrodes
    I, II, III, aVF = (X[:, LEADS.index(k)] for k in ("I", "II", "III", "aVF"))
    dev3 = (III - (II - I)).abs().amax(dim=1)
    devf = (aVF - (II + III) / 2).abs().amax(dim=1)
    check = {"share_of_ecgs_where_III_equals_II_minus_I_within_0.2": round(float((dev3 <= 0.2).float().mean()), 3),
             "share_of_ecgs_where_aVF_equals_(II+III)/2_within_0.2": round(float((devf <= 0.2).float().mean()), 3),
             "median_abs_II_peak": round(float(II.abs().amax(dim=1).median()), 2)}
    save_answer("q3_lead_dropout", {"baseline_mae": round(base, 2), "extra_mae_when_blanked": extra,
                                    "mae_with_only_this_lead": only, "limb_lead_check": check})
    print(base, extra, only, check)

    order = sorted(extra, key=extra.get)
    fig, ax = plt.subplots(figsize=(5, 3.6), facecolor=PAPER_BG)
    style(ax)
    ax.barh(order, [extra[k] for k in order], color=INK, height=0.6)
    ax.set_xlabel("extra error in years when this lead is blanked", fontsize=8, color=INK)
    ax.set_title(f"which leads the network leans on (error with all 12: {base:.2f} y)", fontsize=9, color=INK, loc="left")
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(FIG / f"q3_lead_dropout.{ext}", dpi=200, facecolor=PAPER_BG)


if __name__ == "__main__":
    main()
