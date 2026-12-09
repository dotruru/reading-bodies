# reading bodies

biosignal papers, reproduced. one folder per paper: what they found, their number next to mine, what didn't match, and a layer of my own on top.

reproduced with claude code as my pair.

<!-- index:start -->
<!-- index:end -->

## how each folder works

every paper lives in `papers/NN-name/` and runs on its own:

```
cd papers/NN-name
uv run fetch.py   # downloads the open data into data/ (never committed)
uv run repro.py   # runs the reproduction, writes results.json and figures/
```

datasets, model weights and anything copyrighted stay out of this repo. each folder links to where they live.
