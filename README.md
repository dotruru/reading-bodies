# reading bodies

i rebuild biosignal papers from their public data. each folder has what they found, my numbers next to theirs, where it didn't match, the questions i asked along the way, and what it would take to use it in real life: which devices could do it, who owns the patents, who's allowed to sell it.

reproduced with claude code as my pair.

<!-- index:start -->
| paper | lab | signal | target | theirs | mine | in real life | status |
|---|---|---|---|---|---|---|---|
| [01-ecg-age](papers/01-ecg-age/) | ribeiro (ufmg) · schön (uppsala) | ECG | sami-trop mae (years) | 10.04 | 9.96 | no watch is allowed to do it yet. mayo's patent covers less than its title suggests | reproduced · dissected |
<!-- index:end -->

## the papers

<!-- abstracts:start -->
### [Deep neural network-estimated electrocardiographic age as a mortality predictor](papers/01-ecg-age/)

a neural network can guess your age from 10 seconds of a hospital ecg. people it guessed 8+ years too old were about twice as likely to die over the next few years. i got the same results as the paper, found 426 blank ecgs hiding in the public data, then tested what a watch could record: one lead isn't enough, but two leads recorded together keep most of the signal. in real life: no watch is allowed to do this yet, a device that records two leads is already on sale, and mayo's patent on ecg age covers less than its title suggests.
<!-- abstracts:end -->

## how each folder works

every paper lives in `papers/NN-name/` and runs on its own:

```
cd papers/NN-name
uv run fetch.py   # downloads the open data into data/ (never committed)
uv run repro.py   # runs the reproduction, writes results.json and figures/
```

datasets, model weights and anything copyrighted stay out of this repo. each folder links to where they live.
