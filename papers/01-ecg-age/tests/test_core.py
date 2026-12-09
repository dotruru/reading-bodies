import numpy as np
import pandas as pd
import pytest

from core import age_gap_group, cox_hr, mae_and_r


def test_groups_boundaries():
    real = np.array([50.0, 50.0, 50.0, 50.0, 50.0])
    pred = np.array([58.0, 58.01, 41.99, 42.0, 50.0])
    assert list(age_gap_group(pred, real)) == ["normal", "older", "younger", "normal", "normal"]


def test_mae_and_r():
    real = np.array([20.0, 40.0, 60.0, 80.0])
    pred = real + np.array([2.0, -2.0, 2.0, -2.0])
    mae, r = mae_and_r(pred, real)
    assert mae == pytest.approx(2.0)
    assert r > 0.99


def test_cox_recovers_known_hr():
    rng = np.random.default_rng(0)
    n = 5000
    group = rng.choice(["normal", "older", "younger"], size=n, p=[0.6, 0.2, 0.2])
    age = rng.uniform(20, 80, size=n)
    male = rng.integers(0, 2, size=n)
    true_hr = {"normal": 1.0, "older": 2.0, "younger": 0.7}
    rate = 0.05 * np.array([true_hr[g] for g in group]) * np.exp(0.02 * (age - 50))
    t = rng.exponential(1 / rate)
    cens = rng.uniform(0, 10, size=n)
    df = pd.DataFrame({"time": np.minimum(t, cens), "event": (t <= cens).astype(int),
                       "group": group, "age": age, "male": male})
    out = cox_hr(df, "group", covariates=["age", "male"])
    hr_old, lo, hi = out["older"]
    assert 1.8 <= hr_old <= 2.2 and lo < hr_old < hi
    assert 0.6 <= out["younger"][0] <= 0.8


def test_adjusted_survival_orders_groups():
    from core import adjusted_survival
    rng = np.random.default_rng(1)
    n = 4000
    group = rng.choice(["normal", "older", "younger"], size=n)
    age = rng.uniform(20, 80, size=n)
    # make 'younger' concentrated in old people, so raw curves would mislead
    age = np.where(group == "younger", age + 15, age)
    true_hr = {"normal": 1.0, "older": 2.0, "younger": 0.7}
    rate = 0.03 * np.array([true_hr[g] for g in group]) * np.exp(0.05 * (age - 50))
    t = rng.exponential(1 / rate)
    df = pd.DataFrame({"time": np.minimum(t, 8), "event": (t <= 8).astype(int),
                       "group": group, "age": age, "male": rng.integers(0, 2, size=n)})
    curves = adjusted_survival(df, "group", covariates=["age", "male"])
    end = {g: float(s.iloc[-1]) for g, s in curves.items()}
    assert end["older"] < end["normal"] < end["younger"]
    for s in curves.values():
        assert (np.diff(s.values) <= 1e-12).all()
