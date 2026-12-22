# Experiment log

What was tried on the model, the result, and the decision. Newest first.

## 2026-12-22: Hyperparameter search

**Question:** does tuning `HistGradientBoostingRegressor` beat the fixed settings in `training.py`?

**Setup:** synthetic history (30 days, 8 stations, seed 42) at commit `34687dd`, with the
chronological 70/15/15 split. `RandomizedSearchCV` with 20 candidates, `TimeSeriesSplit(3)` and MAE
scoring, fitted on the training split only. Every trial is in the local MLflow experiment
`bike-availability-tuning`.

| Setup | Validation MAE | Test MAE |
|---|---|---|
| Baseline: no change | 0.6204 | 0.6091 |
| Predict count, current settings | 0.6072 | 0.5969 |
| Predict count, tuned | 0.6100 | 0.6004 |
| Predict change, current settings | 0.6057 | 0.5974 |
| Predict change, tuned | 0.6011 | 0.5913 |

| Search space | Range | Best for count | Best for change |
|---|---|---|---|
| `learning_rate` | 0.01 to 0.2, log | 0.062 | 0.166 |
| `max_iter` | 50 to 399 | 302 | 241 |
| `max_leaf_nodes` | 4 to 31 | 15 | 31 |
| `min_samples_leaf` | 20 to 299 | 68 | 296 |
| `l2_regularization` | 0.01 to 100, log | 2.951 | 7.727 |

**Result:** tuning alone did not help. Predicting the change in bikes and tuning gave the lowest
error, about 1% below the current model on test. A gap that small, from one run with one seed, may
be chance.

**Decision:** keep the current settings. Repeat the search, including the change target, once
training on collected station data works, since the best settings for synthetic data may not carry
over.
