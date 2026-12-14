# Dynamics of the Covariance Matrix on SPD(n)

Patrick Lu and Kyle Sheng, CPSC 4844 final project. The paper is `report.pdf`.

## What the project does

Realized covariance matrices of futures returns are points of the manifold of symmetric positive definite matrices.
The project treats their sequence as a path on that manifold with the affine-invariant metric and tests whether
models built on that geometry forecast the next matrix better than classical models (HAR, EWMA, DCC). It scores
forecasts with Stein and Frobenius loss on walk-forward folds, on 18 CME futures in seven two-year periods from 2010
to 2026 and on eleven US sector funds from 2018 to 2026. It then tests the forecasts in a hedging exercise, in a
trend-following book, and against option prices.

## Layout

| Path | Content |
|---|---|
| `report.pdf`, `report/` | the paper, its LaTeX sources and figures |
| `spdcov/` | library: geometry (`airm.py`), estimators, models, scoring (`evaluate.py`), option trades |
| `pipeline/` | download of the raw data, one-minute panel, tick tables |
| `experiments/` | one script per experiment; the frozen final runs are the `*_final.py` files |
| `tests/` | unit tests on synthetic data |
| `results/` | one folder per experiment: notes (`.md`), tables (`.csv`, `.json`), figures (`.png`) |
| `results/CONFIRMATION_PLAN.md`, `results/CONFIRMATION_PLAN_2.md` | the plans written before the test periods were read, with every amendment and what was run |

## Install

Python 3.12.

```
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q tests
```

All commands below are run from the project root. Scripts are modules: `python -m experiments.<name>`. In the
docstrings `py` stands for `.venv/bin/python -W ignore`. Set `OMP_NUM_THREADS=1`; the scripts parallelise with
processes (`--jobs`). The full set of runs was done on a 32-core machine with 61 GB of memory.

## Data

The data are not included and cannot be redistributed. Reproducing the results from raw data needs both:

1. a paid Databento account (https://databento.com), and
2. a CME market data licence covering the Globex futures and the options on them.

The sector fund and equity option data come from Databento's NYSE Arca (`ARCX.PILLAR`) and OPRA (`OPRA.PILLAR`)
datasets and need the corresponding entitlements. The download scripts read the Databento API key from the file
named by the environment variable `DATABENTO_KEY_FILE`.

| Data | Dataset and schema | Script |
|---|---|---|
| 18 futures, one-minute bars, trades, one-second quotes, 2020 to 2026 | `GLBX.MDP3`: `ohlcv-1m`, `trades`, `bbo-1s` | `pipeline/download.py` |
| the same futures, 2010 to 2020 | `GLBX.MDP3` | `experiments/r5_download.py`, `experiments/r6_download.py` |
| wide universe (up to 40 futures) | `GLBX.MDP3` | `pipeline/download_wide.py` |
| options on the futures, one-minute quotes | `GLBX.MDP3`: `definition`, `bbo-1m` | `experiments/o_download.py`, `experiments/o_build.py` |
| SPY and eleven sector funds, 2018 to 2026 | `ARCX.PILLAR` | `experiments/s_download.py` |
| options on SPY and the sector funds, one-minute quotes | `OPRA.PILLAR`: `definition`, `cbbo-1m` | `experiments/d_build.py` |

Some scripts hold the identifiers of the batch jobs of our own account. With another account, submit the requests
with the `batch` commands of the same scripts and use the job identifiers they print.

Without the data, the tests run, and every table and figure of the paper can be traced to the result files under
`results/`. Forecast and loss arrays (`.npz`, about 1 GB) are not included; the tables computed from them are.

## Commands

Each script documents its options in its docstring. The order below is the order of dependence.

### 1. Download and build the series

```
python -m pipeline.download bars
python -m pipeline.download batch --schemas trades bbo-1s
python -m pipeline.panel --session 08:35 13:15
python -m pipeline.ticks extract
python -m pipeline.ticks consolidate
python -m experiments.r4_data_build panel --period f1      # then: ticks, series, inventory; also --period f2
python -m experiments.r5_data_build panel --period g1      # also g2, g3; then: check, inventory, tables
python -m experiments.s_download run
python -m experiments.s_build series --period s1           # also s2, s3, s4; then: weights, check, inventory
```

The standard series (window length, assets, period) are defined in `spdcov/data.py`.

### 2. Fit and forecast ("train")

Every model is fitted inside the walk-forward folds: 200 training days, then 20-day test blocks. Nothing is fitted on
a test block.

```
python -m experiments.f0_final --configs <series ...> --jobs 8        # classical models
python -m experiments.f1_final --configs <series ...> --jobs 8        # first geometric designs (Section 3)
python -m experiments.a_final  --configs w70 six35 tick_w70 tick_w15  # autoencoders
python -m experiments.r3_rob_final --configs <series ...>             # filter bank with time-of-day factor
python -m experiments.r3_avg_final --configs <series ...>             # average of filter bank and frame model
```

### 3. Score ("evaluate")

```
python -m experiments.f9_final --configs <series ...>                 # holdout tables of Sections 3 to 5
python -m experiments.r3_test_score --configs <series ...> --out <dir>   # 2020-22 test (Section 7)
bash experiments/r4_final_run.sh <period> <label> <daily series> <series ...>   # fresh periods 2016-20 (Section 8)
bash experiments/r5_final_run.sh ...                                  # 2010-16 as built
bash experiments/r6_final_run.sh ...                                  # 2010-16 after the data repair
bash experiments/s_final_run.sh                                       # sector funds (Section 9)
python -m experiments.s_test
python -m experiments.s_corr
```

The fresh-period and sector runs fit, forecast and score in one frozen script each
(`experiments/r4_final.py`, `r5_final.py`, `r6_final.py`, `s_final.py`).

### 4. Option tests and trend book

```
python -m experiments.o_build select --period dev          # then: download, preselect, tidy, inventory, report
python -m experiments.o_forecasts
python -m experiments.o_trade --series tick_w70            # development period; other periods need --frozen <hash>
python -m experiments.d_build bars --period s4             # then: days, select, summary
python -m experiments.s_forecasts
python -m experiments.d_trade --series s4_tick_w70
python -m experiments.p_trend_final --period {dev,hold,pre17} --series {tick,bars}
python -m experiments.p_intra_final --period {dev,hold,pre17} --windows {70,35}
```

The option trades refuse every period but the development one unless `--frozen` gives the hash of the code
recorded in `results/o_options/FREEZE.md` and `results/d_dispersion/FREEZE.md`. Comments in
`experiments/d_trade.py` and `tests/test_o_trade.py` were edited after the freeze, so their hashes no longer equal the recorded ones; no executable
line changed.

### 5. Figures and paper

```
python report/make_figures.py
python report/make_figures_r3.py
python -m experiments.r4_figs
python -m experiments.s_figs
python -m experiments.p_trend_figs
python -m experiments.p_intra_figs
cd report && pdflatex report && pdflatex report
```

## Where each table and figure comes from

| Paper | Script that computes it | Results |
|---|---|---|
| Sections 1 to 6: holdout tables (`report/fig/table_hold_*.tex`), forest and transport figures | `experiments/f0_final.py`, `f1_final.py`, `f9_final.py`; drawn by `report/make_figures.py` | `results/f9_scores/`, `results/f0_baselines/`, `results/f1_riemannian/`, `results/f3_transport/` |
| Geometry: rotation, trajectory, tangent PCA figures | `experiments/g*.py`, `experiments/m*.py` | `results/g_geometry/`, `results/m_embedding/` |
| Autoencoder figure and table | `experiments/a_final.py`, `experiments/a05_figures.py` | `results/a_autoencoder/` |
| Section 7: round-three tables (`report/fig/r3_table_*.tex`) and figures | `experiments/r3_*_final.py`, `r3_test_score.py`; drawn by `report/make_figures_r3.py` | `results/r3_*/`, `report/fig/r3_PROVENANCE.md` |
| Section 8: fresh periods, table and forest plot | `experiments/r4_final.py`, `r5_final.py`, `r6_final.py`; drawn by `experiments/r4_figs.py` | `results/r4_final/`, `results/r5_final/`, `results/r6_final/` |
| Section 9: sector funds table and forest plot | `experiments/s_final.py`, `s_test.py`, `s_corr.py`; drawn by `experiments/s_figs.py` | `results/s_final/` |
| Section 9.2: index against sector options | `experiments/d_trade.py` | `results/d_dispersion/trade/pooled/` |
| Section 10: variance trade against options | `experiments/o_trade.py` | `results/o_options/trade/pooled/` |
| Section 11: trend book tables and figures | `experiments/p_trend_final.py`, `p_intra_final.py`; drawn by `p_trend_figs.py`, `p_intra_figs.py` | `results/p_trend/` |

For Sections 8 to 10 the `% SRC:` comments in `report/r4_section.tex`, `s_section.tex` and `o_section.tex` name the
file and table behind each figure in the text.

## Seeds

Random seeds are fixed in the code: network training, simulated markets in the tests, and the block bootstrap
(blocks of 20 days, 5,000 resamples, seed 0). The classical and filter models have no randomness.
