# turbofan-rul: Remaining-Life Prediction for Jet Engines
An experiment on NASA's C-MAPSS turbofan simulations: given an engine's sensor history so far, how many flight cycles does it have left? The emphasis is on an evaluation that doesn't flatter the model.

Independent project using public NASA data. Not affiliated with NASA.

## Question and data

Maintenance on a fixed schedule replaces parts that still have life left and occasionally misses one that is degrading fast. Predicting remaining useful life (RUL) from sensor readings is the basis for condition-based maintenance.

C-MAPSS (Saxena et al., 2008) simulates turbofan engines run to failure, with 21 sensor channels and 3 operating settings per cycle. This repository reports on subset **FD001**: one operating condition, one fault mode, 100 training engines observed until failure and 100 test engines cut off at an unknown point, with their true RUL given separately. The data isn't redistributed here.

## Protocol

```mermaid
flowchart TD
    raw["train_FD001.txt<br/>100 engines run to failure"] --> lab["RUL labels, capped at 125"]
    lab --> sens["drop the 7 constant sensors"]
    sens --> norm["z-score per operating condition<br/>(training statistics only)"]
    norm --> feat["trailing 30-cycle mean, std, slope<br/>(past cycles only; look-ahead test)"]
    feat --> cv["5-fold GroupKFold by engine<br/>pick the model on CV"]
    cv --> fit["refit on all training engines"]
    test["test_FD001.txt + RUL_FD001.txt"] --> score
    fit --> score["one prediction per test engine<br/>RMSE + NASA score"]
```

1. **Labels:** each training row gets RUL = (last cycle of that engine) − (current cycle), capped at 125. Early in life an engine looks healthy no matter how far from failure it is, so uncapped targets mostly add noise. The cap is a standard choice in the C-MAPSS literature.
2. **Sensor selection:** drop sensors with zero variance (7 of 21 in FD001).
3. **Normalization per operating condition:** FD002/FD004 mix six flight regimes that shift sensor baselines. Z-scoring within each regime removes that shift. Statistics come from training data only.
4. **Features:** for each sensor, trailing-window mean, std, and least-squares slope (window = 30 cycles), computed only from past cycles. There's a test that fails if any feature looks ahead. The slope uses a closed form from rolling sums, checked against `np.polyfit` (on ~23k rows: 2.9 s per-row → 0.22 s for all features).
5. **Validation:** 5-fold `GroupKFold` grouped by *engine*. Splitting by row would put cycles of the same engine on both sides and inflate scores. Each validation engine is scored once, at a randomly chosen cycle, the way the official test set is built.
6. **Evaluation:** on the official test set, one prediction per engine at its last observed cycle, scored by RMSE and the asymmetric NASA scoring function. Late predictions are penalized more than early ones because they're the dangerous mistake.

## Results
100 training engines, 100 test engines, RUL cap 125, 30-cycle windows, seed 0. Two runs gave identical numbers. Produced with Python 3.13, NumPy 2.5.3, pandas 3.0.5, scikit-learn 1.9.1. Other library versions can change the tree models' numbers slightly.

| Model | CV RMSE (5-fold, by engine) | Test RMSE | Test RMSE, truth capped at 125* | NASA score (lower is better) |
|---|---|---|---|---|
| mean baseline | 40.77 ± 3.63 | 43.07 | 41.94 | 33,629 |
| ridge | 18.35 ± 1.30 | 19.48 | 18.17 | 634 |
| random forest | 11.02 ± 2.13 | 13.74 | 12.37 | 256 |
| **gradient boosting** | **10.34 ± 1.27** | **12.87** | **11.46** | **223** |
| MLP | 13.67 ± 2.79 | 18.44 | 17.06 | 596 |

![Test RMSE by model](results/FD001/rmse_by_model.png)
![Gradient boosting predictions vs. true RUL](results/FD001/predictions.png)

**What this shows**
- **Model choice.** Gradient boosting was chosen by cross-validation (lowest CV RMSE) before looking at the test set, and it was also best on the test set.
- **Gap between validation and test.** Every model does worse on the test set than in validation, by 1–5 cycles. The MLP's gap is the largest, which suggests it overfits the engine-level patterns.
- **Where the errors are.** They grow with remaining life. Predictions are clipped at 125, and engines with more than about 120 cycles left are under-predicted by design (see the chart).

**\*Capped truth.** Many papers also cap the *test* labels at 125, which lowers RMSE. The capped column is there only to compare with them. The "Test RMSE" column, against the official uncapped labels, is the stricter number. Protocols differ across papers (caps, windows, test cut-offs), so these results aren't a claim of beating any published model.

## Sensitivity
Gradient boosting, varying one preprocessing choice at a time. This is a check on how fragile the main result is, not a tuning step: the reported model keeps cap 125 and window 30, which were fixed from the literature before any test score was seen. Produced by `python -m rul.ablation --data data/CMAPSSData --subset FD001`; full table in [`results/FD001/ablation.md`](results/FD001/ablation.md).

| RUL cap | CV RMSE | test RMSE | test RMSE, capped truth |
|---:|---:|---:|---:|
| 100 | 7.41 | 16.96 | 7.95 |
| 115 | 9.22 | 13.53 | 10.11 |
| **125** | 10.34 | **12.87** | 11.46 |
| 135 | 12.27 | 13.98 | 13.78 |
| 150 | 15.75 | 15.44 | 15.44 |

| window (cycles) | CV RMSE | test RMSE |
|---:|---:|---:|
| 10 | 17.29 | 18.98 |
| 20 | 15.72 | 15.49 |
| **30** | 10.34 | **12.87** |
| 40 | 11.03 | 12.91 |
| 50 | 8.78 | 13.06 |

What this shows:
- **The cap can't be chosen by cross-validation here.** CV RMSE is measured against capped labels, so it keeps improving as the cap drops, and so does the capped-truth test number. Against the official uncapped labels the trend reverses below 125: a cap of 100 looks best by CV (7.41) and is among the worst on the test set (16.96). This is also why the capped-truth column in the main table shouldn't be read as the headline.
- **Short windows hurt; past 30 cycles it's flat.** 10 and 20 cycles lose 6 and 2.6 cycles of test RMSE. 30, 40 and 50 are within 0.2 cycles of each other on the test set, which one seed and 100 test engines can't separate. CV prefers 50 more strongly than the test set does.

## Threats to validity
- **One subset.** FD001 is the easiest: one operating condition and one fault mode. Nothing here says how the method does on FD002–FD004.
- **Scaling statistics.** Known simplification: the per-condition scaler is fitted on all training engines before the folds are split. That is a small leak of scaling statistics into validation, and on single-condition FD001 it is just one shared linear rescaling.
- **Comparisons with papers.** Caps, window lengths and test cut-offs differ across the literature, so the numbers above aren't a claim of beating any published model.
- **Library versions.** Tree models can move slightly between scikit-learn releases. The versions used are listed with the results.
- **One seed.** Results are deterministic for seed 0. Variation across seeds hasn't been measured.

## Run it
```bash
pip install -r requirements.txt
# Download CMAPSSData.zip from https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data
# and unzip it so the .txt files are in data/CMAPSSData/ (the data is not redistributed here)
python -m rul.experiment --data data/CMAPSSData --subset FD001
python -m pytest -q          # 10 tests, use synthetic data in C-MAPSS format
```
Outputs: `results/FD001/metrics.json`, `results.md`, `predictions.png`, `rmse_by_model.png`.

## Layout
```
rul/data.py        load files, RUL labels, sensor selection, per-condition scaling
rul/features.py    leak-free rolling window features (vectorized slope)
rul/models.py      baseline, ridge, random forest, gradient boosting, MLP
rul/metrics.py     RMSE, NASA asymmetric score
rul/experiment.py  grouped CV + test evaluation + plots (CLI)
rul/ablation.py    sensitivity to the RUL cap and window length
rul/synthetic.py   fake data in C-MAPSS format, for tests only
tests/             10 tests incl. look-ahead leakage and slope-vs-polyfit checks
```

## Technical Notes
- **2026-11-28.** First run on the real FD001 data. Some sensor columns load as integers, which broke the per-condition scaler; the synthetic test data had only floats. Fixed with a cast and a regression test.
- **2026-11-28.** Sensitivity runs for the RUL cap and the window length (`rul/ablation.py`).

## Possible extensions
- FD002–FD004
- A sequence model (1D-CNN or LSTM) on raw windows, on the same engine-grouped split
- Prediction intervals, since a maintenance planner needs a range

## Reference
A. Saxena, K. Goebel, D. Simon, N. Eklund. "Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation." PHM 2008.

## History
Originally developed Jun–Aug 2026. The implementation and results in this repository were written in November 2026 and published on GitHub on November 28, 2026.
