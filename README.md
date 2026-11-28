# Turbofan Engine Remaining-Useful-Life Prediction (NASA C-MAPSS)

Predicting how many flight cycles a jet engine has left before failure, from 21 sensor channels, using NASA's C-MAPSS run-to-failure simulation dataset.

> Independent project using public NASA data. Not affiliated with NASA.

## Why this problem
Airlines do maintenance on fixed schedules, which means replacing parts that still have life left, or occasionally missing a part that's degrading faster than expected. Predicting remaining useful life (RUL) from sensor data enables *condition-based* maintenance. C-MAPSS is the standard public benchmark for this.

## Results (FD001, produced by `python -m rul.experiment --data data/CMAPSSData --subset FD001`)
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

**Not done:** FD002–FD004 (several operating conditions and fault modes), uncertainty estimates, and a sequence model.

## Method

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
5. **Validation:** 5-fold `GroupKFold` grouped by *engine*. Splitting by row would put cycles of the same engine on both sides and inflate scores. Each validation engine is scored once, at a randomly chosen cycle, the way the official test set is built. Known simplification: the per-condition scaler is fitted on all training engines before the folds are split. That is a small leak of scaling statistics into validation, and on single-condition FD001 it is just one shared linear rescaling.
6. **Evaluation:** on the official test set, one prediction per engine at its last observed cycle, scored by RMSE and the asymmetric NASA scoring function. Late predictions are penalized more than early ones because they're the dangerous mistake.

## Run it
```bash
pip install -r requirements.txt
# Download CMAPSSData.zip from https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data
# and unzip it so the .txt files are in data/CMAPSSData/ (the data is not redistributed here)
python -m rul.experiment --data data/CMAPSSData --subset FD001
python -m pytest -q          # 9 tests, uses synthetic data in C-MAPSS format
```
Outputs: `results/FD001/metrics.json`, `results.md`, `predictions.png`, `rmse_by_model.png`.

## Layout
```
rul/data.py        load files, RUL labels, sensor selection, per-condition scaling
rul/features.py    leak-free rolling window features (vectorized slope)
rul/models.py      baseline, ridge, random forest, gradient boosting, MLP
rul/metrics.py     RMSE, NASA asymmetric score
rul/experiment.py  grouped CV + test evaluation + plots (CLI)
rul/synthetic.py   fake data in C-MAPSS format, for tests only
tests/             9 tests incl. look-ahead leakage and slope-vs-polyfit checks
```

## Roadmap
- [x] Real results on FD001
- [ ] FD002–FD004
- [ ] Sequence model (1D-CNN/LSTM) on raw windows, compared fairly with the same split
- [ ] Ablations: RUL cap, window size, per-condition scaling on/off
- [ ] Short technical write-up

## Reference
A. Saxena, K. Goebel, D. Simon, N. Eklund. "Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation." PHM 2008.

## Development note
Built with AI pair-programming (Claude). See `INTERVIEW_NOTES.md` for a walkthrough of the code and its weaknesses.
