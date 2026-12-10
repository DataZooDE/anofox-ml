---
name: anofox-ml-modeling
description: >
  Train and use machine-learning models inside DuckDB with the anofox_ml
  extension (ml_fit_agg, ml_predict). Use to fit one model per store /
  segment, score new rows, predict labels or probabilities, choose an
  estimator kind and its params, explain a fitted model, update a stored
  model with new data, or forecast rows with a NULL target in SQL.
version: 0.5.1
user-invocable: false
---

# anofox_ml — train, predict, inspect

**Extension:** `anofox_ml` v0.5.1 (anofox-ml 0.8) | **DuckDB:** v1.5.6 / v2.0.1 | `INSTALL anofox_ml FROM community; LOAD anofox_ml;`

The model is a value. `ml_fit_agg` is an aggregate that fits one model per group and returns a `BLOB`; any later query predicts by passing that BLOB and a feature list to a scalar function. Features are always one `DOUBLE[]` list, `[x1, x2, …]`, in the same order at fit and predict time.

A typical job: pick a kind → fit on training rows per group into a model table → score held-out rows (evaluation skill) → predict new rows by joining the model table. It is done when the stored models predict the rows the user asked about, with a held-out score next to them.

## Pick a kind and its params

```sql
-- synopsis
ml_fit_agg(kind, y, [x1, x2, …] [, params JSON [, weight]])   -- supervised
ml_fit_agg(kind, [x1, x2, …] [, params JSON [, weight]])      -- unsupervised (scalers, PCA, clustering, …)
```

- `kind` is case-sensitive (`'HistGradientBoostingRegressor'`, `'Svc'`, `'KnnClassifier'`, `'Pca'`). Find it, its defaults and its methods in `ml_estimators()`; tabular data starts well with `HistGradientBoosting*`.
- `params` is a JSON object merged into the defaults; a misspelled name is an error listing the valid ones.
- `y` is `DOUBLE`, or `VARCHAR` labels for a classifier.
- Rows with a NULL target, weight or feature are skipped (semi-supervised kinds keep NULL-target rows as unlabelled).

```sql
-- what is there: probabilistic classifiers, and one kind's defaults
SELECT kind FROM ml_estimators() WHERE list_contains(capabilities, 'predict_proba') ORDER BY kind LIMIT 5;
SELECT default_params FROM ml_estimators() WHERE kind = 'RandomForestClassifier';
```

## One model per group, scored later

```sql
CREATE TABLE store_models AS
SELECT store, ml_fit_agg('HistGradientBoostingRegressor', units, [price, promo, dow],
                         '{"n_estimators": 200, "learning_rate": 0.05}') AS model
FROM train GROUP BY store;

SELECT store, ml_rmse(units, ml_predict(model, [price, promo, dow])) AS rmse
FROM test JOIN store_models USING (store) GROUP BY store ORDER BY store;
```

```sql
-- sample weights (5th argument; params must then be given, '{}' for defaults)
SELECT ml_coefficients(ml_fit_agg('OlsRegressor', units, [price, promo], '{}', 1.0 + promo)) FROM train;
```

A fitting aggregate holds its group in memory; `SET anofox_ml_max_fit_values = n` caps rows × features per group (default 100 million, `0` = off). Sample huge groups with `USING SAMPLE`.

## Fit and predict in one call

For a quick look or a forecast, the table macros fit per group and return every source row with its prediction. Pass the table name as a string, columns unquoted, `1` as `group_col` for one model over everything. Rows with a NULL target are predicted but not trained on: append future rows with `y = NULL` to forecast them. Their features must be known in advance (calendar, planned price / promo); a feature only observed later needs its own forecast first.

| Macro | Adds |
|---|---|
| `ml_fit_predict_by(source, group_col, y_col, x_cols, kind [, params := …])` | `prediction` |
| `ml_fit_predict_proba_by(…same…)` | `prediction`, `label`, `proba`, `classes`, `labels` |

```sql
SELECT store, ml_r2(units, prediction) AS in_sample_r2
FROM ml_fit_predict_by('train', store, units, [price, promo, dow], 'RandomForestRegressor', params := '{"n_estimators": 30}')
GROUP BY store ORDER BY store;
```

## Predict labels, probabilities, other outputs

| Function | Returns |
|---|---|
| `ml_predict(model, x)` | `DOUBLE`: value, class, or the label index for string labels |
| `ml_predict_label(model, x)` | `VARCHAR` class label |
| `ml_predict_proba(model, x)` / `ml_predict_log_proba` | `DOUBLE[]` in the order of `ml_model_info(model).classes` |
| `ml_decision_function(model, x)` | `DOUBLE[]` margins |
| `ml_transform(model, x)` / `ml_inverse_transform` | `DOUBLE[]` features (scalers, PCA, encoders, selectors) |
| `ml_score_samples(model, x)` | per-row scores (densities, outlier scores) |
| `ml_predict_std(model, x)` | predictive std of `GaussianProcessRegressor` |
| `ml_predict_interval(model, x, alpha)` / `ml_predict_set` | intervals and sets: see the evaluation skill |

A method the kind lacks, or a feature list of the wrong length, is an error; `ml_model_info(model).capabilities` lists the methods.

```sql
-- string labels in, labels and probabilities out
WITH m AS (SELECT ml_fit_agg('RandomForestClassifier', churn, [tenure, calls, spend], '{"seed": 0}') AS model FROM customers)
SELECT ml_model_info(model).labels AS labels,
       ml_predict_label(model, [3.0, 5.0, 2.0]) AS label,
       ml_predict_proba(model, [3.0, 5.0, 2.0]) AS proba
FROM m;
```

## Explain a fitted model

| Function | Gives |
|---|---|
| `ml_model_info(model)` | `STRUCT`: `kind`, `n_features`, `classes`, `labels`, `capabilities`, `params`, `n_iter`, `inertia`, `oob_score`, versions |
| `ml_model_kind(model)` | the kind, without decoding |
| `ml_coefficients(model)` | `STRUCT(coef DOUBLE[][], intercept DOUBLE[])` of linear models |
| `ml_feature_importances(model)` | impurity importances of tree / boosting / bagging kinds (Perpetual: total split gain), sum 1 |
| `ml_cluster_centers(model)`, `ml_explained_variance_ratio(model)` | centroids; PCA-like variance ratios |
| `ml_model_fitted(model)` | the whole fitted state as JSON (arrays as `{"v","dim","data"}`) |
| `ml_kneighbors(model, x [, k])` / `ml_radius_neighbors(model, x [, radius])` | `STRUCT(indices, distances)` of the nearest training rows, 0-based in fit input order: fit with `ORDER BY id` to map them back |
| `ml_feature_names_out(model [, names])` | transformer output column names |
| `ml_oob_prediction(model)` / `ml_oob_decision_function(model)` | out-of-bag results of forests / bagging fitted with `oob_score` |
| `ml_leaf_indices(model, x)`, `ml_staged_predict_proba(model, x)` | leaf per tree; boosting probabilities per stage |
| `ml_log_marginal_likelihood(model)`, `ml_predict_cov_agg`, `ml_sample_y_agg` | Gaussian process kernel fit; joint covariance / draws over rows (`ORDER BY`) |
| `ml_bic` / `ml_aic(model, x)`, `ml_sample(model, n)` | GaussianMixture model selection; draws from GaussianMixture / KernelDensity |

Model-agnostic importance: the evaluation skill. For p-values and standard errors use `OlsRegressor` / `RidgeRegressor` with `{"inference": true}` (coefficient table under `summary` in `ml_model_fitted`), or the anofox_statistics extension.

```sql
WITH m AS (SELECT ml_fit_agg('KnnRegressor', units, [price, dow], '{"n_neighbors": 3}' ORDER BY id) AS model FROM train)
SELECT ml_feature_importances(ml_fit_agg('RandomForestRegressor', units, [price, promo, dow], '{"n_estimators": 20, "seed": 0}')) AS fi,
       (SELECT ml_kneighbors(model, [1.0, 3.0]) FROM m) AS nn
FROM train;
```

## Update a stored model

| Function | For |
|---|---|
| `ml_partial_fit_agg(model, [y,] x [, params])` | fold in a new batch: naive Bayes, SGD, PassiveAggressive, MLP; without `y` StandardScaler / MinMaxScaler / MaxAbsScaler / IncrementalPca. Classes are fixed by the first fit |
| `ml_warm_start_agg(model, y, x [, params])` | more boosting stages (GradientBoosting, HGB, LGBM: raise `n_estimators`) or MLP epochs. 100 + 100 trees on the same rows = a 200-tree fit |
| `ml_fit_with_validation_agg(kind, y, x, is_validation [, params [, weight]])` | early stopping on rows you mark as validation (HGB with `"early_stopping": "Enabled"`) |
| `ml_staged_predict(model, x)` | boosting: prediction after every stage (`DOUBLE[]`), to pick the stage count |

Score an updated model on a batch it has not seen yet (the next day's rows), never on the batch just folded in.

```sql
CREATE TABLE nb AS SELECT ml_fit_agg('GaussianNB', churn, [tenure, calls]) AS model FROM customers WHERE id < 500;
-- fold in the next batch; the second argument is the stored model
SELECT ml_predict_label(m2, [3.0, 5.0]) FROM (
  SELECT ml_partial_fit_agg(nb.model, churn, [tenure, calls]) AS m2 FROM customers, nb WHERE id >= 500 GROUP BY nb.model);
```

## Moving models

- `ml_model_export(model)` / `ml_model_import(kind, bytes, n_features [, classes | labels])`: plain anofox-ml registry bytes, to and from Rust (`anofox_ml_registry::load(kind, &bytes)` / `DynModel::to_bytes`).
- BLOBs from older versions keep predicting the same after an upgrade; refitting may differ where a kind's training changed.
- DuckDB-Wasm (browser): the same SQL works, single-threaded and within the tab's memory; `PerpetualRegressor` / `PerpetualClassifier` are not in the wasm builds (use `HistGradientBoosting*`).
