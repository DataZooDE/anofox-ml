---
name: anofox-ml-features
description: >
  Prepare features and learn without labels in DuckDB with the anofox_ml
  extension. Use to scale or transform columns, encode string categories or
  text, fill missing values, cluster / segment rows, find anomalies or
  outliers, reduce dimensions or embed rows, or measure which columns carry
  information in SQL.
version: 0.5.0
user-invocable: false
---

# anofox_ml — features, segments, anomalies, embeddings

Fitting and predicting basics are in the modeling skill.

A transformer is a model like any other: fit it with the unsupervised `ml_fit_agg(kind, [x…] [, params])`, keep the BLOB, and apply it with `ml_transform(model, [x…])`, which returns a `DOUBLE[]`. Fit transformers on training rows only and apply the same BLOB to every later row. Chain steps by feeding one `ml_transform` into the next fit, and concatenate blocks with `list_concat`.

## Scale, transform, reduce dimensions

| Goal | Kinds |
|---|---|
| Scale | `StandardScaler`, `MinMaxScaler`, `MaxAbsScaler`, `RobustScaler`, `Normalizer`, `PowerTransformer`, `QuantileTransformer` |
| Construct (non-linear terms, bins) | `PolynomialFeatures`, `SplineTransformer`, `RcsTransformer`, `KBinsDiscretizer`, `Binarizer`, `Nystroem`, `RbfSampler`, random projections |
| Reduce dimensions | `Pca`, `IncrementalPca`, `KernelPca`, `TruncatedSvd`, `FastIca`, `Nmf`, `SparsePca`, `FactorAnalysis`, `LatentDirichletAllocation` |
| Drop weak columns | `VarianceThreshold`, `SelectKBest`, `GenericUnivariateSelect`, `MutualInformationSelector`, `Rfe`, `Rfecv`, `SequentialFeatureSelector` (the last three take a nested `estimator`) |

`ml_inverse_transform` maps back where the kind supports it; `ml_explained_variance_ratio(model)` tells how many components to keep.

```sql
CREATE TABLE pipe AS
SELECT s, ml_fit_agg('Pca', ml_transform(s, [price, promo, dow]), '{"n_components": 2}') AS pca
FROM train, (SELECT ml_fit_agg('StandardScaler', [price, promo, dow]) AS s FROM train) GROUP BY s;
SELECT ml_explained_variance_ratio(pca) AS evr, ml_transform(pca, ml_transform(s, [1.0, 0.0, 3.0])) AS z FROM pipe;
```

## Fill missing values

A NULL anywhere in the feature list skips the row at fit time and predicts NULL. To let an imputer (`SimpleImputer`, `KnnImputer`, `IterativeImputer`, `MissingIndicator`) see a gap, pass it as `NaN`:

```sql
WITH m AS (SELECT ml_fit_agg('SimpleImputer', [coalesce(tenure, 'NaN'::DOUBLE), calls], '{"strategy": "Median"}') AS imp FROM customers)
SELECT ml_transform(imp, ['NaN'::DOUBLE, 2.0]) FROM m;
```

For multiple imputation, `ml_multiple_impute_agg(id, [x…] [, options] ORDER BY id)` takes NULL elements as missing and returns `n_impute` completed copies (Hmisc `aregImpute`; options `n_impute`, `nk`, `match`, `kinds`, `seed`).

## Encode categories and text

- `OneHotEncoder` / `OrdinalEncoder` fit on `VARCHAR` columns directly: `ml_fit_agg('OneHotEncoder', [city, channel] [, params])`, then `ml_transform(enc, [city, channel])`. Params: `handle_unknown` (`"error"` / `"ignore"`), `drop` (`"first"`, `"if_binary"`). NULL categories encode as NULL; `coalesce(col, 'missing')` keeps them.
- `TargetEncoder` needs `y`; use `ml_fit_transform_agg` for its cross-fitted training encoding.
- Text, no fit: `ml_hashing_vectorize(text, n_features [, options])` (dense) or `ml_hashing_vectorize_sparse` (`STRUCT(indices, values)`). Options `alternate_sign` (true), `norm` (`"l2"` / `null`).
- Text with a vocabulary: `ml_fit_agg('CountVectorizer' | 'TfidfVectorizer' | 'HashingVectorizer', body [, params])` over one `VARCHAR` per row, then `ml_transform(vec, body)`. Output is dense, one column per word: bound it with `min_df` / `max_df_frac`. The vocabulary is in `ml_model_fitted`.

```sql
WITH enc AS (SELECT ml_fit_agg('OneHotEncoder', [plan, channel], '{"handle_unknown": "ignore"}') AS e FROM customers),
     m AS (SELECT e, ml_fit_agg('LogisticRegressor', churn, list_concat(ml_transform(e, [plan, channel]), [tenure, calls])) AS model
           FROM customers, enc GROUP BY e)
SELECT ml_predict_label(model, list_concat(ml_transform(e, ['monthly', 'web']), [3.0, 5.0])) FROM m;
```

```sql
-- fit vectorizer and classifier on training rows only; score held-out rows
WITH v AS (SELECT ml_fit_agg('TfidfVectorizer', body, '{"min_df": 2}') AS vec FROM mails WHERE id % 5 <> 0),
     m AS (SELECT vec, ml_fit_agg('LinearSvc', label, ml_transform(vec, body)) AS model FROM mails, v WHERE id % 5 <> 0 GROUP BY vec)
SELECT ml_accuracy(label, ml_predict_label(model, ml_transform(vec, body))) AS held_out_accuracy
FROM mails, m WHERE id % 5 = 0;
```

## Segment rows, find anomalies, embed rows

Start with the table macros: they fit per group, align results to rows and keep every source column (`id_col` unique per group).

| Macro | Adds |
|---|---|
| `ml_cluster_by(source, group_col, id_col, x_cols, kind [, params := …])` | `cluster` |
| `ml_outlier_score_by(…same…)` | `outlier_score`, **lower = more anomalous** |
| `ml_fit_transform_by(…same…)` | `features DOUBLE[]` |

```sql
SELECT region, cluster, count(*) FROM ml_cluster_by('points', region, id, [x, y], 'KMeans', params := '{"n_clusters": 3}')
GROUP BY ALL ORDER BY ALL;
SELECT id, outlier_score FROM ml_outlier_score_by('points', region, id, [x, y], 'IsolationForest') ORDER BY outlier_score LIMIT 3;
```

Kinds:

- **Segments:** `KMeans`, `MiniBatchKMeans`, `BisectingKMeans` (known count); `Dbscan`, `Hdbscan`, `Optics` (density, label `-1` = noise); `MeanShift` (bandwidth from `ml_estimate_bandwidth_agg`), `Birch`, `AffinityPropagation`, `AgglomerativeClustering`, `SpectralClustering`, `GaussianMixture`, `BayesianGaussianMixture`. Pick the count by fitting several and comparing `ml_silhouette` (higher is better, at most 1):
- **Anomalies:** `IsolationForest`, `LocalOutlierFactor`, `OneClassSvm`, `EllipticEnvelope`; for Gaussian-ish data, the Mahalanobis distance below. When groups (machines, sensors, stores) have different normal levels, score per group (`group_col`): a global score flags whole groups instead of odd rows.
- **Embeddings:** `TSne`, `Isomap`, `LocallyLinearEmbedding`, `ClassicalMds`, …

```sql
WITH k AS (SELECT unnest([2, 3, 4, 5]) AS k),
     c AS (SELECT k, unnest(list([x, y] ORDER BY id)) AS xy,
                  unnest(ml_cluster_agg('KMeans', [x, y], json_object('n_clusters', k, 'seed', 0) ORDER BY id)) AS cluster
           FROM points, k GROUP BY k)
SELECT k, round(ml_silhouette(xy, cluster), 3) AS silhouette FROM c GROUP BY k ORDER BY k;
```

Then describe each segment by its feature averages per cluster.

The macros wrap aggregates that return one entry per input row, **in input order**: `ml_cluster_agg`, `ml_outlier_score_agg`, `ml_fit_transform_agg(kind, [y,] [x…] [, params [, weight]])`. Using them directly, put the same `ORDER BY` inside every aggregate of the query and `unnest` side by side:

```sql
SELECT region, unnest(list(id ORDER BY id)) AS id,
       unnest(ml_cluster_agg('KMeans', [x, y], '{"n_clusters": 3, "seed": 0}' ORDER BY id)) AS cluster
FROM points GROUP BY region ORDER BY region, id LIMIT 5;
```

Clustering on your own distances: `Dbscan`, `Hdbscan`, `Optics` and `AgglomerativeClustering` (not Ward) take distances with `"metric": "Precomputed"`; `AffinityPropagation` (e.g. `-distance`) and `SpectralClustering` (non-negative, e.g. `exp(-distance)`) take similarities with `"affinity": "Precomputed"`. Pass, per point, the list of its values to every point in the same `ORDER BY` order (`list(d ORDER BY other_id) … GROUP BY id`).

## Distances, densities, dependence

| Function | Gives |
|---|---|
| `ml_fit_agg('MinCovDet' \| 'LedoitWolf' \| …, [x…])` + `ml_mahalanobis(model, [x…])` | squared Mahalanobis distance; ≈ χ²(p) for Gaussian rows, so `> 13.8` flags at 0.999 for p = 2 |
| `ml_covariance_agg([x…] [, options])` | `STRUCT(covariance, shrinkage, location)`; `method`: `ledoit_wolf` (default), `oas`, `empirical`, `shrunk`, `mcd` (robust) |
| `ml_covariance(model)` | `STRUCT(location, covariance, precision)` of a covariance kind |
| `ml_mutual_info_agg(y, [x…] [, options])` | which columns carry information on `y`: MI (nats) per feature, as scikit-learn's `mutual_info_*`; `y` may be `VARCHAR` |
| `ml_spectral_embedding_agg(src, dst [, weight [, options]])` | node embeddings over graph edges: `STRUCT(node, embedding)[]` |
| `KernelDensity`, `FactorAnalysis` + `ml_score_samples` | per-row log-likelihood |

```sql
WITH m AS (SELECT region, ml_fit_agg('MinCovDet', [x, y]) AS model FROM points GROUP BY region)
SELECT region, count(*) FILTER (WHERE ml_mahalanobis(model, [x, y]) > 13.8) AS outliers
FROM points JOIN m USING (region) GROUP BY region ORDER BY region;
```
