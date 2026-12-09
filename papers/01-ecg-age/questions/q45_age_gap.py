"""q4 and q5: how good is the network at age, and who lands in each age-gap group (raw, unadjusted).
run from the paper folder: uv run python -m questions.q45_age_gap"""
import numpy as np
import pandas as pd

from core import age_gap_group
from questions.ecg import save_answer
from repro import DATA, FLAT_TRACE_AGE


def main() -> None:
    st = pd.read_csv(DATA / "samitrop" / "exams.csv")
    q4 = {"sami-trop_mae_guess_everyone_average_age": round(float(np.mean(np.abs(st.age - st.age.mean()))), 2)}
    c = pd.read_csv(DATA / "code15" / "exams.csv").dropna(subset=["death", "timey", "nn_predicted_age"])
    c = c[c.nn_predicted_age.round(3) != FLAT_TRACE_AGE]
    c["group"] = age_gap_group(c.nn_predicted_age, c.age)
    q5 = {g: {"n": int((c.group == g).sum()), "median_age": float(c[c.group == g].age.median()),
              "died_pct": round(100 * float(c[c.group == g].death.mean()), 1)}
          for g in ("younger", "normal", "older")}
    q5["median_predicted_age_for_real_age"] = {
        str(a): round(float(c[c.age == a].nn_predicted_age.median()), 1) for a in (25, 50, 75)}
    save_answer("q4_baseline", q4)
    save_answer("q5_raw_groups_code15", q5)
    print(q4, q5)


if __name__ == "__main__":
    main()
