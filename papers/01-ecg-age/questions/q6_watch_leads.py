"""q6: can a watch do it? feed the network only the leads a watch could record, sami-trop.
run from the paper folder: uv run python -m questions.q6_watch_leads"""
import h5py
import matplotlib
import numpy as np
import pandas as pd
import torch

from core import age_gap_group, cox_hr, mae_and_r
from questions.ecg import LEADS, limb_leads_from_i_ii, save_answer
from repro import DATA, FIG, INK, PAPER_BG, load_model, pick_device, style

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

LIMB = ["I", "II", "III", "aVR", "aVL", "aVF"]
CHEST = ["V1", "V2", "V3", "V4", "V5", "V6"]


def main() -> None:
    dev = pick_device("auto")
    model = load_model(dev)
    st = pd.read_csv(DATA / "samitrop" / "exams.csv")
    with h5py.File(DATA / "samitrop" / "exams.hdf5") as f:
        X = torch.tensor(f["tracings"][:], dtype=torch.float32).transpose(-1, -2)

    def only(names: list[str]) -> torch.Tensor:
        x = torch.zeros_like(X)
        for n in names:
            x[:, LEADS.index(n)] = X[:, LEADS.index(n)]
        return x

    derived = only(["I", "II"])
    for name, lead in limb_leads_from_i_ii(X[:, 0], X[:, 1]).items():
        derived[:, LEADS.index(name)] = lead

    @torch.no_grad()
    def evaluate(x: torch.Tensor) -> dict:
        p = np.concatenate([model(x[i:i + 128].to(dev)).squeeze(-1).cpu().numpy() for i in range(0, len(x), 128)])
        mae, r = mae_and_r(p, st.age)
        surv = pd.DataFrame({"time": st.timey, "event": st.death.astype(int), "age": st.age,
                             "male": st.is_male.astype(float), "group": age_gap_group(p, st.age)})
        hr, lo, hi = cox_hr(surv, "group", covariates=["age", "male"])["older"]
        return {"mae": round(mae, 2), "r": round(r, 2), "n_older": int((surv.group == "older").sum()),
                "hr_older": round(hr, 2), "hr_older_ci": [round(lo, 2), round(hi, 2)]}

    cases = {"all 12 leads": X, "only lead i": only(["I"]), "leads i + ii, rest blank": only(["I", "II"]),
             "i + ii + 4 limb leads computed from them": derived, "6 real limb leads": only(LIMB),
             "6 chest leads": only(CHEST)}
    out = {k: evaluate(v) for k, v in cases.items()}
    save_answer("q6_watch_leads", out)
    for k, v in out.items():
        print(f"{k:<42} {v}")

    names = list(out)
    fig, ax = plt.subplots(figsize=(6, 3.4), facecolor=PAPER_BG)
    style(ax)
    y = np.arange(len(names))[::-1]
    for yi, k in zip(y, names):
        v = out[k]
        ax.plot(v["hr_older_ci"], [yi, yi], color=INK, lw=1)
        ax.plot([v["hr_older"]], [yi], "o", color=INK, ms=4)
    ax.axvline(1, color=INK, lw=0.6, ls=(0, (2, 2)))
    ax.set_yticks(y, names, fontsize=7)
    ax.set_xscale("log")
    ax.set_xticks([0.5, 1, 2, 4, 8], ["0.5", "1", "2", "4", "8"])
    ax.set_xlabel("risk of dying when the ecg reads 8+ years older (hazard ratio, 95% ci)", fontsize=7, color=INK)
    ax.set_title("which leads keep the signal", fontsize=9, color=INK, loc="left")
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(FIG / f"q6_watch_leads.{ext}", dpi=200, facecolor=PAPER_BG)


if __name__ == "__main__":
    main()
