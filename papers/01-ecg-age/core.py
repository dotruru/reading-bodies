"""The maths of the reproduction, kept apart from data loading so it can be tested."""
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from scipy.stats import pearsonr

GAP_YEARS = 8.0  # the paper's threshold: ECG-age more than 8 years above or below real age


def age_gap_group(pred: np.ndarray, real: np.ndarray, thresh: float = GAP_YEARS) -> np.ndarray:
    """'older' if pred - real > thresh, 'younger' if < -thresh, else 'normal'."""
    gap = np.asarray(pred, dtype=float) - np.asarray(real, dtype=float)
    return np.where(gap > thresh, "older", np.where(gap < -thresh, "younger", "normal"))


def mae_and_r(pred: np.ndarray, real: np.ndarray) -> tuple[float, float]:
    """Mean absolute error in years and Pearson correlation."""
    pred, real = np.asarray(pred, dtype=float), np.asarray(real, dtype=float)
    return float(np.mean(np.abs(pred - real))), float(pearsonr(pred, real).statistic)


def _fit_cox(df, group_col, ref, time, event, covariates):
    dummies = pd.get_dummies(df[group_col]).drop(columns=[ref]).astype(float)
    data = pd.concat([df[[time, event] + covariates].reset_index(drop=True),
                      dummies.reset_index(drop=True)], axis=1)
    return CoxPHFitter().fit(data, duration_col=time, event_col=event), data, list(dummies.columns)


def cox_hr(df: pd.DataFrame, group_col: str, ref: str = "normal",
           time: str = "time", event: str = "event",
           covariates: list[str] | None = None) -> dict[str, tuple[float, float, float]]:
    """Cox model of the groups against `ref`, adjusted for `covariates`.

    Returns {group: (hazard ratio, 95% CI low, 95% CI high)} for every group except ref.
    """
    cph, _, groups = _fit_cox(df, group_col, ref, time, event, covariates or [])
    s = cph.summary
    return {g: (float(s.loc[g, "exp(coef)"]),
                float(s.loc[g, "exp(coef) lower 95%"]),
                float(s.loc[g, "exp(coef) upper 95%"])) for g in groups}


def adjusted_survival(df: pd.DataFrame, group_col: str, ref: str = "normal",
                      time: str = "time", event: str = "event",
                      covariates: list[str] | None = None) -> dict[str, pd.Series]:
    """Survival curve per group from the adjusted Cox model, with the covariates held at
    the cohort mean (how the paper draws Fig. 2). Returns {group: survival over time}."""
    covariates = covariates or []
    cph, data, groups = _fit_cox(df, group_col, ref, time, event, covariates)
    base = data[covariates].mean()
    curves = {}
    for g in [ref] + groups:
        row = pd.DataFrame([{**base.to_dict(), **{d: float(d == g) for d in groups}}])
        curves[g] = cph.predict_survival_function(row).iloc[:, 0]
    return curves
