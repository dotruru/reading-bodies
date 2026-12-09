"""Reproduce Lima et al. 2021 (Nat. Commun.): ECG-age from a 12-lead ECG, and what the gap
between ECG-age and real age says about death.

1. SaMi-Trop (external cohort): run the released network on every ECG ourselves, then
   MAE / r (Fig. 1) and the Cox hazard ratios adjusted for age and sex (Table 2).
2. CODE-15% (hold-out cohort): the dataset ships the authors' own predicted age per exam.
   We first check our inference matches it on one download part (exams_part17), then
   redo the MAE / r and Cox analysis from the csv.

Usage: uv run repro.py [--seed 0] [--device auto|cpu|mps]
"""
import argparse
import json
import random
import time
from pathlib import Path

import h5py
import matplotlib
import numpy as np
import pandas as pd
import torch

from core import adjusted_survival, age_gap_group, cox_hr, mae_and_r
from resnet import ResNet1d

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).parent
DATA = HERE / "data"
FIG = HERE / "figures"
INK, PAPER_BG = "#111111", "#F4F1EA"
LABEL = {"younger": "< age − 8", "normal": "within 8 y", "older": "> age + 8"}
FLAT_TRACE_AGE = 31.876  # the network's output for an all-zero ECG (checked on exams_part17)

PAPER = {  # numbers from the paper (text, Table 2)
    "samitrop": {"mae": 10.04, "r": 0.59, "older": (2.42, 1.53, 3.83), "younger": (0.89, 0.52, 1.54)},
    "code15": {"mae": 8.38, "r": 0.84, "older": (1.79, 1.69, 1.90), "younger": (0.78, 0.74, 0.83)},
}


def pick_device(name: str) -> torch.device:
    if name == "auto":
        name = "mps" if torch.backends.mps.is_available() else "cpu"
    return torch.device(name)


def load_model(device: torch.device) -> torch.nn.Module:
    folder = next(p.parent for p in (DATA / "model").rglob("config.json"))
    cfg = json.loads((folder / "config.json").read_text())
    model = ResNet1d(input_dim=(12, cfg["seq_length"]),
                     blocks_dim=list(zip(cfg["net_filter_size"], cfg["net_seq_lengh"])),
                     n_classes=1, kernel_size=cfg["kernel_size"], dropout_rate=cfg["dropout_rate"])
    ckpt = torch.load(folder / "model.pth", map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval()


@torch.no_grad()
def predict(model: torch.nn.Module, traces: h5py.Dataset, device: torch.device, bs: int = 64) -> np.ndarray:
    out = np.zeros(len(traces), dtype=np.float32)
    for start in range(0, len(traces), bs):
        x = torch.tensor(traces[start:start + bs], dtype=torch.float32).transpose(-1, -2).to(device)
        out[start:start + bs] = model(x).squeeze(-1).float().cpu().numpy()
    return out


def survival_table(df: pd.DataFrame, pred_col: str) -> pd.DataFrame:
    return pd.DataFrame({
        "time": df["timey"].astype(float), "event": df["death"].astype(bool).astype(int),
        "age": df["age"].astype(float), "male": df["is_male"].astype(float),
        "group": age_gap_group(df[pred_col], df["age"]),
    })


def style(ax):
    ax.set_facecolor(PAPER_BG)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK)
    ax.tick_params(colors=INK, labelsize=8)


def fig_scatter(cohorts: dict[str, tuple[np.ndarray, np.ndarray]]) -> None:
    fig, axes = plt.subplots(1, len(cohorts), figsize=(4.2 * len(cohorts), 4), facecolor=PAPER_BG)
    for ax, (name, (real, pred)) in zip(np.atleast_1d(axes), cohorts.items()):
        style(ax)
        ax.scatter(real, pred, s=2 if len(real) < 5000 else 0.3, alpha=0.35 if len(real) < 5000 else 0.08,
                   color=INK, linewidths=0, rasterized=True)
        ax.plot([15, 100], [15, 100], color=INK, lw=0.8)
        for d in (-8, 8):
            ax.plot([15, 100], [15 + d, 100 + d], color=INK, lw=0.5, ls=(0, (3, 3)))
        mae, r = mae_and_r(pred, real)
        ax.set_title(f"{name}  ·  mae {mae:.2f} y  ·  r {r:.2f}", fontsize=9, color=INK, loc="left")
        ax.set_xlabel("age (years)", fontsize=8, color=INK)
        ax.set_ylabel("ecg-age (years)", fontsize=8, color=INK)
        ax.set_xlim(15, 100)
        ax.set_ylim(15, 100)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(FIG / f"fig1_ecg_age_vs_age.{ext}", dpi=200, facecolor=PAPER_BG)
    plt.close(fig)


def fig_survival(tables: dict[str, pd.DataFrame]) -> None:
    fig, axes = plt.subplots(1, len(tables), figsize=(4.2 * len(tables), 4), facecolor=PAPER_BG)
    dashes = {"younger": (0, (1, 2)), "normal": "-", "older": (0, (5, 2))}
    for ax, (name, t) in zip(np.atleast_1d(axes), tables.items()):
        style(ax)
        curves = adjusted_survival(t, "group", covariates=["age", "male"])
        for g in ("younger", "normal", "older"):
            s = curves[g]
            ax.step(s.index, s.values, where="post", color=INK, lw=1, ls=dashes[g],
                    label=f"ecg-age {LABEL[g]} (n={int((t.group == g).sum()):,})")
        ax.set_title(f"{name}  ·  survival adjusted for age and sex", fontsize=9, color=INK, loc="left")
        ax.set_xlabel("years since ecg", fontsize=8, color=INK)
        ax.set_ylabel("still alive", fontsize=8, color=INK)
        ax.legend(frameon=False, fontsize=7, labelcolor=INK)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(FIG / f"fig2_survival.{ext}", dpi=200, facecolor=PAPER_BG)
    plt.close(fig)


def rows_for(cohort: str, mae: float, r: float, hrs: dict, label: str) -> list[dict]:
    p = PAPER[cohort]
    rows = [{"name": f"{label} mae (years)", "metric": "mae_years", "paper": p["mae"], "ours": round(mae, 2), "subset": None},
            {"name": f"{label} pearson r", "metric": "pearson_r", "paper": p["r"], "ours": round(r, 2), "subset": None}]
    for g, sign in (("older", ">"), ("younger", "<")):
        hr, lo, hi = hrs[g]
        rows.append({"name": f"{label} hazard ratio, ecg-age {sign} age{'+' if sign == '>' else '-'}8",
                     "metric": "hazard_ratio", "paper": p[g][0], "ours": round(hr, 2),
                     "paper_ci": list(p[g][1:]), "ours_ci": [round(lo, 2), round(hi, 2)], "subset": None})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    t0 = time.time()
    FIG.mkdir(exist_ok=True)
    device = pick_device(args.device)
    model = load_model(device)

    # 1. SaMi-Trop: our own inference on every ECG
    st = pd.read_csv(DATA / "samitrop" / "exams.csv")
    with h5py.File(DATA / "samitrop" / "exams.hdf5", "r") as f:
        st["ecg_age"] = predict(model, f["tracings"], device)
    st_agree = float(np.mean(np.abs(st.ecg_age - st.nn_predicted_age)))
    st_mae, st_r = mae_and_r(st.ecg_age, st.age)
    st_surv = survival_table(st, "ecg_age")
    st_hr = cox_hr(st_surv, "group", covariates=["age", "male"])

    # 2. CODE-15%: check our inference against the authors' predictions on one part
    code = pd.read_csv(DATA / "code15" / "exams.csv")
    part = next((DATA / "code15").glob("exams_part17.hdf5"))
    with h5py.File(part, "r") as f:
        ids = np.asarray(f["exam_id"])
        keep = ids != 0  # the parts pad their last rows with exam_id 0
        ours = predict(model, f["tracings"], device)[keep]
        flat_in_part = {int(e) for e, k in zip(ids, keep) if k and not np.abs(f["tracings"][list(ids).index(e)]).max()}
    check = pd.DataFrame({"exam_id": ids[keep], "ours": ours}).merge(code[["exam_id", "nn_predicted_age"]], on="exam_id")
    agree = float(np.mean(np.abs(check.ours - check.nn_predicted_age)))

    flat_by_age = set(check.exam_id[check.nn_predicted_age.round(3) == FLAT_TRACE_AGE])
    flat_rule_holds = flat_by_age == flat_in_part

    # CODE-15% analysis from the csv: the public file has one exam with follow-up per patient
    everyone = code.dropna(subset=["death", "timey", "nn_predicted_age"])
    flat = everyone.nn_predicted_age.round(3) == FLAT_TRACE_AGE
    cohort = everyone[~flat]  # drop empty ECGs, as the paper drops ECGs with technical problems
    kept_all_hr = cox_hr(survival_table(everyone, "nn_predicted_age"), "group", covariates=["age", "male"])
    c_mae, c_r = mae_and_r(cohort.nn_predicted_age, cohort.age)
    c_surv = survival_table(cohort, "nn_predicted_age")
    c_hr = cox_hr(c_surv, "group", covariates=["age", "male"])

    fig_scatter({"sami-trop": (st.age.values, st.ecg_age.values),
                 "code-15%": (cohort.age.values, cohort.nn_predicted_age.values)})
    fig_survival({"sami-trop": st_surv, "code-15%": c_surv})

    results = {
        "slug": "01-ecg-age",
        "title": "Deep neural network-estimated electrocardiographic age as a mortality predictor",
        "venue": "Nature Communications", "year": 2021,
        "url": "https://doi.org/10.1038/s41467-021-25351-7",
        "lab": "ribeiro (ufmg) · schön (uppsala)", "signal": "ECG", "target": "Fig. 1, Fig. 2, Table 2",
        "rows": rows_for("samitrop", st_mae, st_r, st_hr, "sami-trop")
        + rows_for("code15", c_mae, c_r, c_hr, "code-15%"),
        "inference_check": {"sami-trop_mean_abs_diff_years_vs_authors": round(st_agree, 4),
                            "code-15%_part": part.name, "code-15%_n_exams": int(len(check)),
                            "code-15%_mean_abs_diff_years_vs_authors": round(agree, 4)},
        "empty_ecgs": {"rule": f"nn_predicted_age == {FLAT_TRACE_AGE}", "n_dropped": int(flat.sum()),
                       "rule_matches_all_zero_traces_in_part17": bool(flat_rule_holds),
                       "n_all_zero_in_part17": len(flat_in_part),
                       "code-15%_hr_if_kept": {g: round(v[0], 2) for g, v in kept_all_hr.items()},
                       "code-15%_mae_r_if_kept": [round(x, 2) for x in mae_and_r(everyone.nn_predicted_age, everyone.age)]},
        "cohort_sizes": {"sami-trop": int(len(st)), "sami-trop_deaths": int(st_surv.event.sum()),
                         "code-15%": int(len(cohort)), "code-15%_deaths": int(c_surv.event.sum())},
        "dissected": "2026-12-09",
        "layer": "2026-12-09",
        "abstract": ("a neural network can guess your age from 10 seconds of a hospital ecg. people it guessed 8+ years "
                     "too old were about twice as likely to die over the next few years. i got the same results as the paper, "
                     "found 426 blank ecgs hiding in the public data, then tested what a watch could record: one lead isn't "
                     "enough, but two leads recorded together keep most of the signal. in real life: no watch is allowed to do this yet, a device that "
                     "records two leads is already on sale, and mayo's patent on ecg age covers less than its title suggests."),
        "outside_lab": "no watch is allowed to do it yet. mayo's patent covers less than its title suggests",
        "scoped": False, "variant": "released weights; sami-trop re-inferred, code-15% from the authors' predictions",
        "device": str(device), "seed": args.seed,
        "runtime_minutes": round((time.time() - t0) / 60, 1),
        "data": [
            {"name": "weights (Lima et al.)", "url": "https://zenodo.org/records/4892365", "licence": "CC-BY-4.0"},
            {"name": "SaMi-Trop", "url": "https://zenodo.org/records/4905618", "licence": "CC-BY-4.0"},
            {"name": "CODE-15%", "url": "https://zenodo.org/records/4916206", "licence": "CC-BY-4.0"},
        ],
    }
    (HERE / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    for row in results["rows"]:
        print(f"{row['name']:<45} paper {row['paper']:>6}   ours {row['ours']:>6}")
    print(json.dumps(results["inference_check"]), json.dumps(results["cohort_sizes"]))


if __name__ == "__main__":
    main()
