# reading bodies

biosignal papers, reproduced. one folder per paper: what they found, their number next to mine, what didn't match, and a layer of my own on top.

reproduced with claude code as my pair.

<!-- index:start -->
| paper | lab | signal | target | theirs | mine | status |
|---|---|---|---|---|---|---|
| [01-ecg-age](papers/01-ecg-age/) | ribeiro (ufmg) · schön (uppsala) | ECG | sami-trop mae (years) | 10.04 | 9.96 | reproduced · dissected |
<!-- index:end -->

## the papers

<!-- abstracts:start -->
### [Deep neural network-estimated electrocardiographic age as a mortality predictor](papers/01-ecg-age/)

a neural network reads your age from a 10-second hospital ecg. people whose ecg it reads 8+ years too old were about twice as likely to die during follow-up. i reproduced it within the paper's intervals, found 426 empty ecgs in the public data, then asked whether a watch could do the same: with leads i and ii and textbook lead maths, it keeps most of the signal.
<!-- abstracts:end -->

## how each folder works

every paper lives in `papers/NN-name/` and runs on its own:

```
cd papers/NN-name
uv run fetch.py   # downloads the open data into data/ (never committed)
uv run repro.py   # runs the reproduction, writes results.json and figures/
```

datasets, model weights and anything copyrighted stay out of this repo. each folder links to where they live.
