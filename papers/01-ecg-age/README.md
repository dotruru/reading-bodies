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
uv run pytest     # tests for the age-gap groups, cox model, adjusted survival and r-peak detection

# the questions section
uv run python -m questions.q1_heart_rate
uv run python -m questions.q2_beat_shape
uv run python -m questions.q3_lead_dropout
uv run python -m questions.q45_age_gap
uv run python -m questions.q6_watch_leads
```

data: [weights](https://zenodo.org/records/4892365) · [sami-trop](https://zenodo.org/records/4905618) · [code-15%](https://zenodo.org/records/4916206), all cc-by-4.0. `resnet.py` is the authors' model, copied unchanged under their mit licence.

## questions

questions that came up while taking this paper apart. each one: my guess first, then what the data says. everything is measured on the 1,631 sami-trop ecgs unless it says otherwise. the scripts are in `questions/` and every number is in `questions/answers.json`.

### does your heart beat faster as you get older?

**my guess:** yes. i had it the wrong way round, it's children whose hearts beat fast.

**what the data says:** no. resting heart rate sits at 64–66 beats a minute in every age group from under 40 to over 70 (1,609 people, correlation with age 0.04). it's children whose hearts beat much faster: newborns 100–205, toddlers 80–140, settling to 60–100 by the teens ([healthdirect](https://www.healthdirect.gov.au/symptoms/resting-heart-rate)). what drops with age is your *maximum* heart rate ([pubmed](https://pubmed.ncbi.nlm.nih.gov/25389634/)). so the network isn't reading speed.

![heart rate by age](figures/q1_heart_rate_by_age.png)

### then what changes in the shape of a heartbeat?

**my guess:** taller, because skin gets thinner with age so more signal reaches it. same speed, same direction.

**what the data says:** the average beat of under-40s (solid) against people 70 and over (dashed):

![average heartbeat, young vs old](figures/q2_beat_young_vs_old.png)

- **height:** partly. the main spike is 19% taller in chest lead v5 and 11% taller summed over all 12 leads, but about the same in lead ii. the t wave, the reset after each beat, looks a little flatter in the average beat, but person by person that difference isn't significant.
- **speed:** not measured precisely. by eye the beats line up in time, so if anything changes it's small.
- **direction:** the biggest change. in lead avf, which looks up from the feet, the young average spike points strongly up (0.30) and the old one barely does (0.11). the electrical wave swings left and up with age (median −16° under 40, −23° over 70).

every difference is small for any one person (correlations around 0.1), so no single feature gives your age away. these are chagas patients too, and chagas damages the heart's wiring in a way that swings it left, so some of this may be the disease getting worse with time rather than ageing.

### which lead does the network need most?

**my guess:** avf, since it showed the most striking difference.

**what the data says:** i blanked one lead at a time and measured how much worse the age guesses got. losing lead i costs 2.4 years. losing avf costs 0.1.

![which leads the network leans on](figures/q3_lead_dropout.png)

the six limb leads come from only three electrodes (right arm, left arm, left leg), so avf isn't new information: avf = (ii + iii) / 2 and iii = ii − i ([einthoven's law](https://www.unm.edu/~lkravitz/EKG/einthoven.html)). in this data that holds in 98% and 96% of the ecgs. blank avf and the same swing is still inside leads i and ii.

lead i is the one an apple watch records. with only lead i, the error jumps to 18 years. that isn't a fair test of a watch, because this network never saw a blanked lead while training. whether a model trained on lead i alone can read heart age is an open question.

### how can a network that's bad at guessing age flag who is more likely to die?

guessing everyone is the average age gets you within 10.58 years. the network gets 9.96. it's barely better than a blind guess, yet people whose ecg reads 8+ years older were 2.4× as likely to die during follow-up, after adjusting for age and sex. that's an association in this cohort, not proof the heart's "age" causes anything.

**my answer:** because guessing that far off is a signal that something might be wrong with the heart itself.

**why that works:** the network learned what a typical heart looks like at each age. when a 55-year-old's heart looks 70, the error is partly a measure of wear.

### why do people with "younger" hearts die more in the raw numbers?

in code-15% (233k people), 4.5% of the "ecg reads younger" group died against 3.0% of the "ecg reads older" group, the opposite of the paper. the "younger" group's median age is 65; the "older" group's is 41.

**my answer:** because the network pulls everyone's guess toward the middle age.

**why that's enough:** the pull is small on average (real 75-year-olds get a median guess of 72, real 25-year-olds 30), but the guesses spread about 10 years either way. a 75-year-old only needs a guess under 67 to land in "younger", while a 25-year-old would need one under 17, which almost never happens. so old people pile into "younger" and young people into "older", and old people die more. comparing each person only with others of the same age and sex (the cox model) undoes this: older-looking heart 1.77×, younger-looking 0.79×.

### can a watch do it?

**my guess:** a watch can still read it if it records the core leads, like lead i and lead ii.

**what the data says:** mostly yes, if you do the maths first. the network was given only what a watch could record, with every other lead blank:

| what the network gets | age error | risk if the ecg reads 8+ y older |
|---|---|---|
| all 12 leads | 9.96 y | 2.38× (1.51–3.74) |
| only lead i, a normal watch ecg | 18.16 y | no signal (0.99×) |
| leads i + ii, the rest blank | 16.07 y | only 88 people flagged, too few to trust |
| i + ii + the 4 limb leads computed from them | 10.03 y | 2.09× (1.20–3.66) |
| the 6 real limb leads | 10.03 y | 2.10× (1.20–3.66) |
| only the 6 chest leads | 13.88 y | 1.63× (1.01–2.64) |

![which leads keep the signal](figures/q6_watch_leads.png)

handing the network i and ii with the rest blank fails, because it never saw blank leads while training. computing iii, avr, avl and avf from i and ii first gives exactly the numbers of the real limb leads, and keeps most of the risk signal. a watch can record lead i on the wrist and lead ii by touching the watch to the leg or belly ([pubmed](https://pubmed.ncbi.nlm.nih.gov/31658713/)).

**what's not tested:** the two leads have to come from the same heartbeats, and a watch records them one after the other, so the beats would need lining up first. watch electrodes are noisier than hospital ones. and this is one cohort of chagas patients with 104 deaths, so the intervals are wide.

## aru's layer

### what this paper means outside the lab

the paper gives everything away: code under mit, weights and the public data under cc-by. so who is selling this, and what's stopping them?

**no watch is allowed to tell you your heart's age yet.** every consumer watch ecg the fda has cleared is cleared for one job: a single lead, checked for atrial fibrillation. apple in 2018 ([den180044](https://www.accessdata.fda.gov/cdrh_docs/pdf18/DEN180044.pdf)), samsung ([k201168](https://www.accessdata.fda.gov/cdrh_docs/pdf20/K201168.pdf)) and fitbit ([k200948](https://www.accessdata.fda.gov/cdrh_docs/pdf20/K200948.pdf)) in 2020, withings in 2025 ([k240795](https://www.accessdata.fda.gov/cdrh_docs/pdf24/K240795.pdf)). apple's "health age" from september 2026 is built from vo2 max, resting heart rate, sleep and hrv, not the ecg ([apple](https://apple.com/newsroom/2026/09/apple-advances-health-and-fitness-capabilities-using-apple-intelligence/)).

**the two-lead trick from question 6 is already a cleared device.** alivecor's kardiamobile 6l records lead i and lead ii at the same time and derives iii, avr, avl and avf, the exact maths used above. the fda cleared it in 2019 ([k183319](https://www.accessdata.fda.gov/cdrh_docs/pdf18/K183319.pdf), [k210753](https://www.accessdata.fda.gov/cdrh_docs/pdf21/K210753.pdf)). recording both leads at once solves the "same heartbeats" problem a watch has. i couldn't find anyone running an age model on it.

**rebuilding twelve leads from fewer is the frontier.** heartbeam was cleared in december 2025 for a 12-lead ecg synthesised from 3 leads, but only for reading certain arrhythmias by hand, and it is "not intended to replace a standard 12-l ecg" ([k250258](https://www.accessdata.fda.gov/cdrh_docs/pdf25/K250258.pdf)). alivecor's kardia 12l takes 8 leads from 5 electrodes and is sold to clinicians ([alivecor](https://alivecor.com/press/press_release/alivecor-announces-fda-clearance-new-cardiac-determinations-kardia-12l-ecg-system)).

**cleared ecg ai predicts one disease at a time.** anumana has clearances for weak pumping, meaning low ejection fraction, in 2023 ([k232699](https://www.accessdata.fda.gov/cdrh_docs/pdf23/K232699.pdf)), and for pulmonary hypertension ([k252360](https://www.accessdata.fda.gov/cdrh_docs/pdf25/K252360.pdf)) and cardiac amyloidosis ([k253801](https://www.accessdata.fda.gov/cdrh_docs/pdf25/K253801.pdf)) in 2026. eko got low ejection fraction from ecg plus heart sounds in 2024 ([k233409](https://www.accessdata.fda.gov/cdrh_docs/pdf23/K233409.pdf)). "your heart pumps weakly" is a finding a doctor can act on. "your heart looks old" isn't, yet.

**the patent is narrower than its title.** mayo clinic was granted [us12539087b2](https://patents.google.com/patent/US12539087B2/en), "ecg-based age and sex estimation", on 3 february 2026 (filed 2019, priority 2018). google patents lists it as active, with an adjusted expiry of 23 september 2041. it has 13 claims and only one is independent, claim 1. claim 1 doesn't stop at estimating age. it also requires generating "a prediction of a sex of the mammal", comparing the estimate with real age, and then:

> "based on the estimated-chronologic age difference, determining, by the processor, whether to invoke a second ECG-based estimation process using the ECG of the mammal based on a pre-defined threshold, wherein the second ECG-based estimation process includes providing data representing the ECG of the mammal to a model that is trained to predict a second attribute of the mammal ... comprising a cardiac ejection fraction of the mammal."

so a plain age-gap score, with no sex prediction and no ejection-fraction step, doesn't match that wording. this is my reading of the claim text as of december 2026, not legal advice. what a claim covers is decided by patent lawyers and courts.

**mayo already tried it on apple watches.** a 1,000-person study from 2021–22 adapted 12-lead age networks to watch ecgs ([nct05450809](https://clinicaltrials.gov/study/NCT05450809)). i couldn't find published age results. the same group showed watch ecgs can flag low ejection fraction (auc 0.885, [nature medicine 2022](https://doi.org/10.1038/s41591-022-02053-1)).

**the data is the moat, not the model.** the released weights and the 15% public sample can be used commercially with credit. the full code dataset, over 2 million ecgs, is "restricted to non-commercial research purposes" ([the paper's data statement](https://pmc.ncbi.nlm.nih.gov/articles/PMC8387361/)). anyone can ship this network. nobody can retrain it on the full data for a product.

**the open gap:** two simultaneous leads keep most of the death-risk signal here, cleared hardware already records two simultaneous leads, and nobody sells heart age. what's missing is a study on real two-lead consumer recordings with deaths as the outcome.
