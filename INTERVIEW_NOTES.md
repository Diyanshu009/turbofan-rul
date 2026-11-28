# Interview Notes: Turbofan RUL project
Read this until you can say every answer without looking. Then explain each file out loud.

## 30-second pitch
"I built a model that predicts how many flight cycles a jet engine has left before failure, using NASA's C-MAPSS sensor data. The interesting parts were avoiding data leakage, since cycles from one engine can't be on both sides of a split, and handling different flight conditions that shift sensor readings. I compared five models, from a mean baseline up to gradient boosting, using grouped cross-validation and NASA's asymmetric scoring function. On the FD001 test set gradient boosting gets an RMSE of 12.87 cycles, against 43.07 for predicting the mean."

## 2-minute walkthrough
1. **Data:** 100 training engines run to failure; test engines stop early. 21 sensors and 3 operating settings per cycle.
2. **Labels:** RUL = last cycle − current cycle, capped at 125, because a healthy engine at cycle 10 looks the same whether it has 300 or 200 cycles left.
3. **Preprocessing:** drop constant sensors; z-score per operating condition using training stats only.
4. **Features:** rolling 30-cycle mean, std and slope per sensor, using only past data.
5. **Validation:** GroupKFold by engine.
6. **Result + what you'd do next:** sequence models, ablations.

## Questions you WILL get
**Why cap RUL at 125?** Early-life readings carry no signal about distance to failure. An uncapped target forces the model to guess wildly early on and hurts RMSE. 125 is the common choice; an ablation would justify it for your data.

**What's data leakage here and how did you prevent it?** (1) Row-level splits put the same engine in train and validation, so GroupKFold by unit. (2) Scaling stats from train only. (3) Rolling features only look backward; `test_window_features_never_look_ahead` checks this.

**Why RMSE *and* the NASA score?** RMSE treats early and late errors the same. Predicting more life than remains is dangerous, so the NASA score penalizes late errors exponentially harder (divisor 10 vs 13).

**How is the slope computed?** Closed-form least squares from rolling sums: (n·Σxy − Σx·Σy)/(n·Σx² − (Σx)²). On ~23k rows the per-row version took 2.9 s for slopes alone; the closed form computes *all* window features in 0.22 s. A test checks it against `np.polyfit`.

**Why gradient boosting over a neural net?** On tabular features with ~20k rows, boosted trees are usually stronger and faster. A sequence model on raw windows is the fair comparison, and it's on the roadmap.

**What would you do with more time?** Sequence models, FD002/FD004 (multiple conditions and fault modes), prediction intervals (an airline wants "between 20 and 35 cycles," not a single number), and per-engine error analysis.

**What was hard / a bug you hit?** Honest answer from development: the first slope implementation used a per-row Python function and the test suite took 3 minutes. Switching to the closed form brought it down sharply. Also, the synthetic test data accidentally made "constant" sensors vary between engines, and a test caught it.

## Things to be honest about
- You built this with AI pair-programming. If asked, say so plainly: "I used Claude as a pair programmer, and I can walk through every line and every design choice." Only say you *designed* a part if you changed or decided it yourself — so run ablations and make your own changes before interviews.

## What a reviewer will challenge
- **"Is the result reproducible?"** Yes on the same library versions: two runs gave identical numbers (Python 3.13, NumPy 2.5.3, pandas 3.0.5, scikit-learn 1.9.1). Newer library versions can move the tree models slightly, which the README says.
- **"Real data broke something?"** It did: some sensor columns load as integers, and the scaler failed on them. The synthetic data had only floats. Fixed with a cast and a regression test, which is a good "bug the tests missed" story.
- **"Your CV and test scores aren't comparable."** They used to not be. CV scored every row of each validation engine, while the test set scores one point per engine. It now scores each validation engine once, at a random cycle, like the test set (fixed 2026-11-28; a good "bug I found" story).
- **"Scaler leakage."** The per-condition scaler is fitted on all training engines before the folds are split. That's a small leak; on FD001 it is one shared linear rescaling and doesn't change rankings. A purist fix fits it inside each fold.
- **"FD001 is the easy subset."** One operating condition and one fault mode. FD002/FD004 test the per-condition scaling; report them before claiming it works.
- **"Hand-made features vs deep learning."** Published deep models on FD001 report test RMSE of roughly 12–16 (for example, Li et al. 2018 reported about 12.6 with a 1D CNN). Compare against such numbers rather than claiming state of the art, and check the source before quoting it.

## Exercises (modify and debug)
1. Change the RUL cap from 125 to none and to 100. Re-run and explain the change in RMSE and NASA score.
2. Break leak-freedom on purpose: make `window_features` use a centred window. Watch `test_window_features_never_look_ahead` fail and explain why.
3. Fit the scaler inside each CV fold and compare CV RMSE before and after.
4. Add the window size (10, 30, 50) as an ablation table.
