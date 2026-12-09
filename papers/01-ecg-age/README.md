# your heart's age, read from an ecg

paper: [deep neural network-estimated electrocardiographic age as a mortality predictor](https://doi.org/10.1038/s41467-021-25351-7) · lima, ribeiro, paixão et al. · nature communications 2021 · [their code](https://github.com/antonior92/ecg-age-prediction)

## what they found

a residual network trained on 1.5 million brazilian 12-lead ecgs predicts a person's age from 10 seconds of heart signal. the interesting part is when it gets the age wrong. people whose ecg reads more than 8 years older than they are had a higher risk of dying over the next few years (hazard ratio 1.79), and people whose ecg reads more than 8 years younger had a lower risk (0.78), after adjusting for real age and sex. it held up in two outside cohorts, including sami-trop, a group of patients with chagas disease.

## what i reproduced

- **sami-trop (1,631 patients, 104 deaths):** ran the released network on every ecg myself, then the age error, the correlation and the cox model adjusted for age and sex.
- **code-15% (233,221 patients, 8,318 deaths):** the dataset ships the authors' predicted age for each exam. i ran the network on one of its download parts (5,779 ecgs) and my predictions match theirs to within 0.0001 years, then redid the analysis on the whole cohort from their predictions.
- figure 1 (ecg-age against real age) and figure 2 (survival curves adjusted for age and sex).

not reproduced: the elsa-brasil cohort, which needs a request to its steering committee.

## their number vs mine

| | paper | mine |
|---|---|---|
| sami-trop mean absolute error | 10.04 y | 9.96 y |
| sami-trop correlation (r) | 0.59 | 0.60 |
| sami-trop hazard ratio, ecg-age > age + 8 | 2.42 (1.53–3.83) | 2.38 (1.51–3.74) |
| sami-trop hazard ratio, ecg-age < age − 8 | 0.89 (0.52–1.54) | 0.95 (0.55–1.64) |
| code-15% mean absolute error | 8.38 y | 8.43 y |
| code-15% correlation (r) | 0.84 | 0.84 |
| code-15% hazard ratio, ecg-age > age + 8 | 1.79 (1.69–1.90) | 1.77 (1.67–1.88) |
| code-15% hazard ratio, ecg-age < age − 8 | 0.78 (0.74–0.83) | 0.79 (0.74–0.83) |

95% confidence intervals in brackets. all numbers come from `results.json`.

![ecg-age against real age](figures/fig1_ecg_age_vs_age.png)

![survival adjusted for age and sex](figures/fig2_survival.png)

## gaps

- **cohort size.** the paper analysed 218,169 code-15% patients. the public csv has 233,647 with follow-up, one exam each, and nothing in it says which ones the paper left out. the hazard ratios still land inside the paper's confidence intervals.
- **426 empty ecgs.** in the public code-15% release, 426 exams have a trace that is all zeros, and the network gives every one of them the same age, 31.876. i checked this on the part i downloaded: the 8 all-zero traces there are exactly the 8 exams with that age. i dropped them, since the paper excluded ecgs with technical problems. i decided this after seeing the data, so here are the numbers with them kept: mean absolute error 8.45, r 0.84, hazard ratios 1.77 and 0.79. the hazard ratios don't move.
- **sami-trop, younger group.** the "ecg reads younger" hazard ratio isn't significant in the paper or here (both intervals cross 1). with 294 people and 104 deaths in the whole cohort, there isn't enough data to say.
- **survival curves.** raw curves by group are misleading here, because an ecg that reads 8+ years younger mostly happens in people who are already old. figure 2 holds age and sex at the cohort mean, the way the paper draws it.

## how to run

```
uv run fetch.py   # ~1.2 GB from zenodo: released weights, sami-trop, code-15% csv + one part
uv run repro.py   # ~20 s on an m-series mac (mps), writes results.json and figures/
uv run pytest     # tests for the age-gap groups, cox model and adjusted survival
```

data: [weights](https://zenodo.org/records/4892365) · [sami-trop](https://zenodo.org/records/4905618) · [code-15%](https://zenodo.org/records/4916206), all cc-by-4.0. `resnet.py` is the authors' model, copied unchanged under their mit licence.

## questions

_soon._

## aru's layer

_soon._
