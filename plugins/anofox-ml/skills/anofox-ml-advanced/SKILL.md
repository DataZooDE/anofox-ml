---
name: anofox-ml-advanced
description: >
  Harder modeling tasks and monitoring in DuckDB with the anofox_ml
  extension. Use to combine or calibrate models, set a decision threshold,
  model rates per exposure or several targets at once, rank results, build
  pipelines, use CatBoost categories or text, get per-prediction
  uncertainty, or watch a deployed model for drift and unlabelled error in
  SQL.
version: 0.5.0
user-invocable: false
---

# anofox_ml — combined models, special targets, monitoring

Fitting and predicting basics are in the modeling skill.

Every kind here still fits with `ml_fit_agg` and predicts with the usual functions; the composition lives in the `params` JSON. A nested model is a spec `{"estimator": "<kind>", "estimator_params": {…}}`, and `SELECT default_params FROM ml_estimators() WHERE kind = '…'` shows every option of a wrapper.

## Wrap or combine models

| Task | Kind and params |
|---|---|
| Average several models | `VotingRegressor` / `VotingClassifier`: `estimators: [spec, …]`, optional `weights`; classifier `voting` `"hard"` / `"soft"` |
| Learn how to blend models | `StackingRegressor` / `StackingClassifier`: `estimators: [spec, …]`, `final_estimator: spec`, `cv`, `passthrough`, `stack_method` |
| Reduce variance of one model | `BaggingEstimatorRegressor` / `BaggingEstimatorClassifier`: one nested `estimator` |
| Turn a binary classifier multiclass | `OneVsRestClassifier`, `OneVsOneClassifier`: one nested `estimator` |
| Trustworthy probabilities | `CalibratedClassifierCV`: `estimator` (default `LinearSvc`), `method` `"sigmoid"` / `"isotonic"`, `cv`, `ensemble` |
| Choose the decision threshold | `FixedThresholdClassifier` (`estimator`, `threshold` on the positive-class probability); `TunedThresholdClassifierCV` tunes it by CV for `scoring`: `BalancedAccuracy` (default), `Accuracy`, `F1`, `Precision`, `Recall` (binary) |
| Skewed positive target | `TransformedTargetRegressor`: `regressor: spec` fitted on `func(y)` (`"log"`, `"log1p"`, `"sqrt"`) or on a `transformer` kind's output; predictions mapped back |
| Few labels, many unlabelled rows | `SelfTrainingClassifier`, `LabelPropagation`, `LabelSpreading`: rows with a NULL target are the unlabelled rows of the fit |
| Preprocessing and model as one BLOB | `Pipeline` (`steps`: specs, transformers then an estimator), `FeatureUnion` (`transformer_list`), `ColumnTransformer` (`transformers`, `remainder`), `SelectFromModel`; `ml_predict` / `ml_transform` on the raw features |

```sql
SELECT ml_r2(units, ml_predict(model, [price, promo, dow])) AS test_r2 FROM test, (
  SELECT ml_fit_agg('StackingRegressor', units, [price, promo, dow], '{"cv": 3,
         "estimators": [{"estimator": "RidgeRegressor", "estimator_params": {}},
                        {"estimator": "RandomForestRegressor", "estimator_params": {"n_estimators": 20}}],
         "final_estimator": {"estimator": "OlsRegressor", "estimator_params": {}}}') AS model FROM train);
```

```sql
-- threshold tuned for F1; read it back from the fitted state, check it on held-out rows
WITH m AS (SELECT ml_fit_agg('TunedThresholdClassifierCV', churned, [x1, x2],
                  '{"estimator": "LogisticRegressor", "estimator_params": {}, "scoring": "F1"}') AS model FROM customers WHERE id < 700)
SELECT (ml_model_fitted(model)::JSON->>'threshold')::DOUBLE AS threshold, ml_f1(churned, ml_predict(model, [x1, x2])) AS held_out_f1
FROM customers, m WHERE id >= 700 GROUP BY model;
```

## Counts or rates per exposure

`ml_fit_with_offset_agg(kind, y, [x…], offset [, params [, weight]])` for `PoissonRegressor`, `GammaRegressor`, `TweedieRegressor`, `BinomialRegressor` (proportions `y`, trials as `weight`). The offset is on the link scale, e.g. `ln(exposure)`. `ml_predict(model, x, offset)` gives the expected value at that exposure; `ml_predict(model, x)` the value at offset 0 (the rate).

```sql
WITH p AS (SELECT *, 1 + id % 4 AS years, (hash(id, 'k') % 3)::DOUBLE AS claims FROM customers),
     m AS (SELECT ml_fit_with_offset_agg('PoissonRegressor', claims, [tenure, calls], ln(years), '{"alpha": 0}') AS model FROM p)
SELECT ml_predict(model, [24.0, 2.0], ln(3)) AS expected_in_3_years, ml_predict(model, [24.0, 2.0]) AS per_year FROM m;
```

Check overdispersion before trusting Poisson: the Pearson dispersion `Σ (y − μ)² / μ / (n − p)` should be near 1. Well above 1, the point predictions stay usable but uncertainty is understated: switch to `TweedieRegressor` with `"power"` between 1 and 2 and `"link_power": 0` (log link), or to a negative binomial model in the anofox_statistics extension.

```sql
WITH m AS (SELECT ml_fit_with_offset_agg('PoissonRegressor', claims, [age], ln(policy_years), '{"alpha": 0}') AS model FROM policies)
SELECT sum((claims - mu) ** 2 / mu) / (count(*) - 2) AS dispersion
FROM (SELECT claims, ml_predict(model, [age], ln(policy_years)) AS mu FROM policies, m);
```

## Several targets at once

- `MultiOutputRegressor` (nested `estimator` per target), `RegressorChain` (`order`), `MultiTaskLasso` / `MultiTaskElasticNet` (+ CV kinds) fit unsupervised on `list_concat(x, y)` with `y_columns` = number of targets; predict with X alone through `ml_predict_targets(model, x)` → `DOUBLE[]`.
- Relating two blocks of columns: `Cca`, `PlsCanonical`, `PlsSvd` fit on `[X | Y]` the same way; `ml_transform` scores X, `ml_transform_y(model, y)` scores Y. `PlsRegression` is an ordinary one-target regressor.

```sql
WITH m AS (SELECT ml_fit_agg('MultiOutputRegressor', [price, promo, dow, units, revenue],
                  '{"estimator": "RidgeRegressor", "y_columns": 2}') AS model FROM train)
SELECT ml_predict_targets(model, [1.0, 0.0, 3.0]) AS units_and_revenue FROM m;
```

## Rank results within a query

`ml_fit_with_group_agg(kind, relevance, [x…], query_id [, params [, weight]])` for `LgbmRanker` (LambdaRank) or the ranking objectives of `LgbmRegressor` / `CatBoostRegressor`; `ml_predict` gives scores, rank within a query by `row_number() OVER (PARTITION BY query_id ORDER BY score DESC)`. Hold out whole queries, not rows, and score the ranking with NDCG@k (there is no aggregate for it; the SQL is below).

```sql
CREATE TABLE ranked AS
WITH m AS (SELECT ml_fit_with_group_agg('LgbmRanker', relevance, [x1, x2], query_id) AS model FROM search_log WHERE query_id < 80)
SELECT query_id, relevance, row_number() OVER (PARTITION BY query_id ORDER BY ml_predict(model, [x1, x2]) DESC) AS pos,
       row_number() OVER (PARTITION BY query_id ORDER BY relevance DESC) AS ideal_pos
FROM search_log, m WHERE query_id >= 80;
SELECT query_id, relevance FROM ranked WHERE pos <= 3 ORDER BY query_id, pos LIMIT 6;   -- top 3 per query
SELECT avg(dcg / idcg) AS ndcg_at_3 FROM (
  SELECT query_id, sum(CASE WHEN pos <= 3 THEN (2 ** relevance - 1) / log2(pos + 1) END) AS dcg,
         sum(CASE WHEN ideal_pos <= 3 THEN (2 ** relevance - 1) / log2(ideal_pos + 1) END) AS idcg
  FROM ranked GROUP BY query_id) WHERE idcg > 0;
```

## CatBoost with categories, text, embeddings

- Categories: `CatBoostRegressor` / `CatBoostClassifier` take `cat_features` (0-based positions in the feature list) holding integer codes, e.g. `dense_rank() OVER (ORDER BY city) - 1`.
- Text and embeddings: `ml_fit_with_features_agg(kind, y, [x…], [text…], [embedding…] [, params [, weight]])`: text columns as `VARCHAR[]`, embedding vectors as `DOUBLE[][]` (either may be `[]`); predict with `ml_predict` / `ml_predict_label` / `ml_predict_proba(model, x, text, embeddings)`.

## Uncertainty of each prediction

`GaussianProcessRegressor` (default kernel `1.0 * RBF(1.0)`): `ml_predict_std(model, x)` next to `ml_predict`; the sd grows away from the training data. For coverage-guaranteed intervals around any model, use conformal prediction (evaluation skill).

```sql
WITH m AS (SELECT ml_fit_agg('GaussianProcessRegressor', units, [dow]) AS gp FROM train WHERE store = 'store_0' AND day < 100)
SELECT d AS dow, ml_predict(gp, [d]) AS mean, ml_predict_std(gp, [d]) AS sd FROM m, (SELECT unnest([0.0, 3.0, 6.0, 20.0]) AS d);
```

## Monitor a deployed model

Cut production rows into chunks (weeks, batches) and compare each with a reference period the model is known to work on. The two macros take their data differently:

- **Did the inputs shift?** `ml_domain_classifier_drift_by(source, chunk_col, id_col, x_cols, reference [, kind, params, folds := 5, threshold := 0.55, seed])` reads **one** table, `source` (name as a string); `reference` is a **value of `chunk_col`** in it, not a table. With separate reference and production tables, `UNION ALL` them first with a chunk label. A classifier tells each chunk's rows from the reference chunk's; out-of-fold ROC AUC ≈ 0.5 means no drift. Returns `chunk, n_reference, n_rows, auc, threshold, drifted`.
- **How large is the error while labels are not in yet?** `ml_dle_estimate_by(reference, analysis, chunk_col, y_col, pred_col, x_cols [, kind, params])` reads **two** tables by name: labelled `reference` rows with the model's prediction in `pred_col`, and unlabelled `analysis` rows chunked by `chunk_col`. Direct loss estimation (NannyML DLE) learns the absolute / squared error on the reference rows. Returns `chunk, n_rows, estimated_mae, mae_sampling_error, estimated_rmse, rmse_sampling_error`.
- **Which features drifted?** Fit a classifier on reference vs. the drifted chunk and read `ml_feature_importances`.

```sql
-- reference: the validated period; production: live rows with a week column
CREATE TABLE monitored AS
SELECT id, 'reference' AS chunk, price, promo, dow FROM reference
UNION ALL SELECT id, week, price, promo, dow FROM production;
SELECT chunk, round(auc, 2) AS auc, drifted
FROM ml_domain_classifier_drift_by('monitored', chunk, id, [price, promo, dow], 'reference') ORDER BY chunk;

SELECT chunk, round(estimated_mae, 2) AS est_mae, round(estimated_rmse, 2) AS est_rmse
FROM ml_dle_estimate_by('reference', 'production', week, units, forecast, [price, promo, dow]) ORDER BY chunk;
```
