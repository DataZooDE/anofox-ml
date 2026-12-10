# Changelog

## [0.5.1] - 2026-12-10

Built for **DuckDB v1.5.6** and **v2.0.1** (DuckDB-Wasm: v1.5.6 and v2.0.0), with [anofox-ml](https://github.com/sipemu/anofox-ml) **0.8** from crates.io. Install it with `INSTALL anofox_ml FROM community`, or from the zips below (unsigned; see [Installation](https://github.com/DataZooDE/anofox-ml#installation)). Try it in the browser: https://datazoode.github.io/anofox-ml/

### Changed
- The Claude Code skills (`plugins/anofox-ml`) are organised around tasks (train per group, segment rows, cross-validate, monitor a deployed model, …), with shorter descriptions and fixes from a task-based evaluation: the drift macro's `reference` is a chunk value, examples for learning to rank, choosing the cluster count, reading a tuned threshold and checking Poisson overdispersion (#116).

### Added
- Ranking metrics `ml_ndcg` and `ml_dcg` `(relevance, score [, options])`, one query per group, matching scikit-learn's `ndcg_score` / `dcg_score` (options `k`, `gain`, `ignore_ties`) (#117).

## [0.5.0] - 2026-12-02

Built for **DuckDB v1.5.6** and **v2.0.1** (DuckDB-Wasm: v1.5.6 and v2.0.0), with [anofox-ml](https://github.com/sipemu/anofox-ml) **0.8** from crates.io. Install it with `INSTALL anofox_ml FROM community`, or from the zips below (unsigned; see [Installation](https://github.com/DataZooDE/anofox-ml#installation)). Try it in the browser: https://datazoode.github.io/anofox-ml/

### Changed
- DuckDB 2.0 builds are for v2.0.1, the release community-extensions builds against, so `INSTALL anofox_ml FROM community` works in a 2.0.1 CLI once the community build is updated (#109). The DuckDB-Wasm 2.0 builds stay on v2.0.0, the engine `@duckdb/duckdb-wasm` bundles.
- anofox-ml 0.8: 217 estimator kinds (from 196). New: `LassoLars`, `RidgeClassifierCV`, `NearestNeighbors`, `RadiusNeighborsTransformer`, `SgdOneClassSvm`, `GraphicalLasso` / `GraphicalLassoCV`, `Mds`, dictionary learning and sparse coding (`DictionaryLearning`, `MiniBatchDictionaryLearning`, `SparseCoder`, `MiniBatchSparsePca`), kernel approximations (`AdditiveChi2Sampler`, `SkewedChi2Sampler`, `PolynomialCountSketch`), `PatchExtractor`, `ClassifierChain`, `MultiOutputClassifier`, `OutputCodeClassifier`, and the biclusterings `SpectralCoclustering` / `SpectralBiclustering` (fit only; labels in `ml_model_fitted`, sipemu/anofox-ml#299). Models stored with 0.2, 0.4, 0.5 and 0.6 load and predict identically (new 0.6 fixture).
- **Breaking:** `PerpetualRegressor` with `PoissonLoss`, `GammaLoss` or `TweedieLoss` predicts the mean instead of perpetual's raw score (the log of the mean), as scikit-learn and LightGBM. Drop any `exp(ml_predict(...))` workaround (#107).
- The DuckDB 2.0 `wasm_threads` build is dropped: extension-ci-tools now links it with shared memory, which Rust's prebuilt standard library can't join, and no `wasm_threads` extension loads in DuckDB-Wasm anyway. `wasm_eh` and `wasm_mvp` are unchanged.
- `ml_learning_curve_agg`'s training sizes truncate fractional row counts, as scikit-learn (sipemu/anofox-ml#275).

### Added
- Clustering on a precomputed matrix for `Hdbscan`, `Optics`, `AgglomerativeClustering` (distances, `"metric": "Precomputed"`), `AffinityPropagation` and `SpectralClustering` (similarities, `"affinity": "Precomputed"`), as `Dbscan` already did (#97).
- SQL functions for the anofox-ml 0.8 registry methods (#111): `ml_staged_predict_proba`, `ml_staged_decision_function`, `ml_leaf_indices`, `ml_oob_prediction`, `ml_oob_decision_function`, `ml_log_marginal_likelihood`, `ml_sample`, `ml_radius_neighbors`, `ml_feature_names_out`, and the aggregates `ml_bic`, `ml_aic`, `ml_perplexity`, `ml_predict_cov_agg`, `ml_sample_y_agg`. `ml_predict_interval` gives the Wald interval of the mean for the GLMs fitted with `inference`.
- `LgbmRegressor` takes `boost_from_average` (default `true`); `false` starts boosting from a raw score of 0, as LightGBM (#108).
- `ml_feature_importances` for `PerpetualRegressor` and `PerpetualClassifier`: total split gain, summing to 1 (#107).

## [0.4.0] - 2026-11-19

Built for **DuckDB v1.5.6** and **v2.0.0**, with [anofox-ml](https://github.com/sipemu/anofox-ml) **0.6** from crates.io. Install it with `INSTALL anofox_ml FROM community`, or from the zips below (unsigned; see [Installation](https://github.com/DataZooDE/anofox-ml#installation)). Try it in the browser: https://datazoode.github.io/anofox-ml/

### Added
- `ml_fit_with_features_agg(kind, y, x, text, embeddings [, params [, weight]])` and `ml_predict` / `ml_predict_label` / `ml_predict_proba(model, x, text, embeddings)`: CatBoost text features (`VARCHAR[]`) and embedding features (`DOUBLE[][]`) besides the numeric ones (#95).
- `ml_confusion_matrix`, `ml_classification_report`, `ml_roc_curve` and `ml_precision_recall_curve`: table-valued metric aggregates, matching scikit-learn (#98).
- `ml_model_export(model)` and `ml_model_import(kind, bytes, n_features [, classes | labels])`: move models to and from anofox-ml in Rust as plain registry bytes (#100).
- Model selection aggregates: `ml_learning_curve_agg`, `ml_validation_curve_agg`, `ml_permutation_test_agg`, `ml_nested_cv_agg` and `ml_bootstrap_validate_agg` (.632, .632+ and optimism-corrected estimates); `bootstrap` and `bootstrap_stratified` methods for `ml_cv_splits_agg` (#99).
- Clustering on a precomputed distance matrix: `Dbscan` with `"metric": "Precomputed"` and one row of distances per point, now tested and documented. `Hdbscan`, `Optics` and the others wait on sipemu/anofox-ml#276 (#97).

## [0.3.0] - 2026-11-12

Built for **DuckDB v1.5.6** and **v2.0.0**, with [anofox-ml](https://github.com/sipemu/anofox-ml) **0.6** from crates.io. Install it with `INSTALL anofox_ml FROM community`, or from the zips below (unsigned; see [Installation](https://github.com/DataZooDE/anofox-ml#installation)). Try it in the browser: https://datazoode.github.io/anofox-ml/

### Changed
- anofox-ml 0.6: 196 estimator kinds (from 188). New: `Pipeline`, `FeatureUnion`, `ColumnTransformer`, `SelectFromModel`, `LabelEncoder`, numeric `OrdinalEncoder`, `LgbmRanker` and `CatBoostMultiRegressor`. Models stored with 0.2, 0.4 and 0.5 load and predict identically (new 0.5 fixture, written by `scripts/blob_fixture.sql`). Refitting LightGBM or CatBoost can differ slightly: 0.6 fixed two LightGBM split-finding details and made some CatBoost defaults follow CatBoost's own (#93).

### Fixed
- README examples: `KernelDensity` had no `FROM`, the warm start continued a 3-feature model with 2 features, and the staged-prediction example used a table it never created (#87).

### Added
- `ml_fit_with_group_agg(kind, y, x, query [, params [, weight]])`: learning to rank (`LgbmRanker`, and the ranking objectives of `LgbmRegressor` / `CatBoostRegressor`) (#93).
- 0.2.0 is published as a DuckDB community extension: `INSTALL anofox_ml FROM community` (#4).
- CI runs `test/sql` in a real browser (headless Chromium, `test/wasm/browser.mjs`) on DuckDB-Wasm 2.0 `wasm_eh`, through the playground page (#89).
- Browser playground on GitHub Pages (https://datazoode.github.io/anofox-ml/): DuckDB-Wasm with anofox_ml and example queries; each release deploys it with its wasm builds (#88).
- CI runs every SQL example of the README and the Claude Code skills against the Linux build in a stock DuckDB CLI (#87).

## [0.2.0] - 2026-11-11

Built for **DuckDB v1.5.6** and **v2.0.0**, with [anofox-ml](https://github.com/sipemu/anofox-ml) **0.5** from crates.io. This is the version submitted as a DuckDB community extension (#4). The release binaries are unsigned; see [Installation](https://github.com/DataZooDE/anofox-ml#installation).

### Fixed
- DuckDB-Wasm: fits and predictions work. The wasm builds loaded, but every fit and prediction failed, because DuckDB-Wasm cannot start the threads of the extension's thread pools; they now run on the current thread there (#84).

### Changed
- Errors from a panic caught in the Rust core include the panic message.
- `PerpetualRegressor` / `PerpetualClassifier` are not in the wasm builds: the perpetual crate starts its own threads on every fit (#84).
- `ml_inverse_transform` no longer rejects inputs of the transformed width (PCA components, one-hot columns); the model checks the width itself (#11).
- anofox-ml 0.5: 188 estimator kinds (from 144), among them voting / stacking / calibration / transformed-target / multi-output meta-estimators, Gaussian processes, PLS / CCA, multi-task lasso, LARS CV, text vectorizers and more. Stored models from 0.2 and 0.4 load and predict identically. `ml_predict_log_proba` is native where the estimator has it (finite where probabilities underflow).
- Building from source needs Rust 1.88 (was 1.87), for the PerpetualBooster kinds (#47).

### Added
- Claude Code plugin with four skills (`anofox-ml-modeling`, `-features`, `-evaluation`, `-advanced`): `/plugin marketplace add DataZooDE/anofox-ml`. `make check_skills` runs every SQL example in them against the built extension.
- DuckDB-Wasm: CI runs the SQL tests in DuckDB-Wasm (`test/wasm`; `wasm_eh` on DuckDB 1.5.6 and 2.0), and the wasm builds cover DuckDB 2.0 as well. WASM builds pin their Rust toolchain in CMake, so the community-extensions CI builds them too (#84).
- `ml_tune_agg` with `search: "tpe"`: Bayesian optimisation with a tree-structured Parzen estimator (Optuna's univariate TPE), seeded and thread-count independent (#5).
- DuckDB-Wasm: the wasm builds link the Rust core (the 0.1.0 wasm builds didn't load) and releases attach them again; CI checks the module has no unresolved FFI imports (#29).
- Text vectorizers on `VARCHAR` documents: `ml_fit_agg(kind, text [, params])` for `CountVectorizer`, `TfidfVectorizer` and `HashingVectorizer`, and `ml_transform(model, text)`, matching scikit-learn (#14).
- Meta-estimators through `ml_fit_agg`, with tests against scikit-learn and recipes: `VotingRegressor` / `VotingClassifier` (weights, hard / soft voting), `StackingRegressor` / `StackingClassifier`, `CalibratedClassifierCV` and `TransformedTargetRegressor` (#12).
- Multi-target kinds (`MultiOutputRegressor`, `RegressorChain`, `MultiTaskLasso`, …) fitted on `[X | Y]` with `y_columns`, and `ml_predict_targets(model, x)` for their per-target predictions (#11).
- `ml_predict_std(model, x)`: predictive standard deviation of `GaussianProcessRegressor` (#11).
- `OlsRegressor` / `RidgeRegressor` with `inference: true`: prediction intervals through `ml_predict_interval` and the coefficient table in `ml_model_fitted` (#11).
- Tests for the new kinds `LassoLarsIC`, `BinomialRegressor`, `IsotonicRegressor`, `GaussianProcessClassifier`, numeric `OneHotEncoder` and `BaggingEstimator*` (#11).
- GLM offsets / exposure: `ml_fit_with_offset_agg(kind, y, x, offset [, params [, weight]])` and `ml_predict(model, x, offset)` for Poisson, Gamma, Tweedie and Binomial regression (#18).
- `ml_transform_y(model, y)`: Y scores of `Cca`, `PlsCanonical` and `PlsSvd`. Models fitted on `[X | Y]` (`y_columns`) store the width of X, so `ml_transform` / `ml_predict` take X alone (#18).
- The feature selection kinds `Rfe`, `Rfecv` and `SequentialFeatureSelector` (nested estimator) work through `ml_fit_agg` / `ml_transform`, matching scikit-learn (#18).
- `ml_partial_fit_agg`: incremental batches for naive Bayes, SGD, PassiveAggressive, MLP, the scalers and IncrementalPca; MLP warm start through `ml_warm_start_agg` (#17).
- `ml_kneighbors(model, x [, k])`: nearest training rows of the kNN models (#16).
- DuckDB 2.0 support: the same source builds and passes the tests against DuckDB v1.5.6 and v2.0.0; CI builds both and releases attach binaries for both (#66).
- `ml_feature_importances(model)` for tree and boosting kinds; `n_iter`, `inertia` and `oob_score` in `ml_model_info` (#10).
- `ml_predict_interval` / `ml_predict_set` for the conformal kinds: split, CV+ / jackknife+, normalised, CQR, Mondrian and classifier sets (#6). New aggregates `ml_set_coverage`, `ml_mean_set_size` and `ml_mean_pinball_loss`.
- Tests that model BLOBs saved with anofox-ml 0.2 still load and predict the same (#48).
- `ml_staged_predict(model, x)` for the boosting kinds and `ml_fit_with_validation_agg` for early stopping on an explicit validation set (#46).
- `ml_warm_start_agg(model, y, x [, params])`: continue training a stored gradient-boosting / HGB / LGBM model (#17).
- Covariance: `ml_covariance_agg` methods `shrunk` and `mcd` (robust) and a `location` field; `ml_covariance(model)` and `ml_mahalanobis(model, x)` for fitted covariance estimators (#45).
- TF-IDF recipe: `TfidfTransformer` on hashed counts, tested against scikit-learn (#14).
- `ml_estimators()` has a `capabilities` column; calling a method a model lacks names what it supports and which kinds have the method (#9).
- `ml_rfe_agg`: recursive feature elimination, matching scikit-learn's `RFE` (#18).
- `ml_domain_classifier_drift_by`: multivariate drift per chunk by a domain classifier's cross-validated ROC AUC (#43).
- `ml_dle_estimate_by`: direct loss estimation of MAE / RMSE per chunk without labels (#42).
- PerpetualBooster: `PerpetualRegressor` / `PerpetualClassifier` (one `budget` parameter instead of learning rate and tree count), also as the base model of CQR (#47).
- Semi-supervised fits: for `LabelPropagation`, `LabelSpreading` and `SelfTrainingClassifier`, rows with a NULL target are unlabelled rows of the fit instead of being skipped (#44).

## [0.1.0] - 2026-11-08

First release. It is built for **DuckDB v1.5.6** and bundles [anofox-ml](https://github.com/sipemu/anofox-ml) **0.4** from crates.io. The binaries below are unsigned; see [Installation](https://github.com/DataZooDE/anofox-ml#installation). The API may still change before the community-extension release (#4).

### Estimators
- 144 scikit-learn-compatible estimators, selected by `kind` (`SELECT * FROM ml_estimators()`). They cover trees and boosting (including LightGBM- and CatBoost-style boosting), SVMs, neighbours, naive Bayes, discriminant analysis, MLPs, linear models and GLMs, clustering, outlier detection, decomposition and manifold learning, covariance and density, preprocessing, meta-estimators (one-vs-rest, one-vs-one, threshold tuning, self-training), conformal models and baselines.

### SQL surface
- **Fit and predict:** `ml_fit_agg` fits one model per `GROUP BY` group and returns it as a `BLOB`. Then `ml_predict`, `ml_predict_label`, `ml_predict_proba`, `ml_predict_log_proba`, `ml_decision_function`, `ml_transform` / `ml_inverse_transform`, `ml_score_samples`. JSON parameters, sample weights, and string labels or categorical features.
- **Per-row aggregates:** `ml_cluster_agg`, `ml_outlier_score_agg`, `ml_fit_transform_agg`, and the fit-predict table macros (`ml_fit_predict_by`, `ml_cluster_by`, `ml_outlier_score_by`).
- **Model inspection:** `ml_model_info`, `ml_model_kind`, `ml_model_fitted`, `ml_coefficients`, `ml_cluster_centers`, `ml_explained_variance_ratio`, `ml_permutation_importance_agg`.
- **Evaluation:** metric aggregates (`ml_r2`, `ml_rmse`, `ml_roc_auc`, `ml_log_loss`, …), cross-validation splitters as fold-assignment table functions, cross-validated predictions and scores.
- **Hyperparameter tuning:** `ml_tune_agg` with grid, random and successive-halving search.
- **Conformal prediction:** `ml_conformalize_agg`, `ml_predict_interval`, `ml_predict_set`, `ml_conformal_margin`, `ml_coverage`, `ml_interval_score`.
- **Text features:** `ml_hashing_vectorize`.
- **Statistics helpers:** `ml_mutual_info_agg`, `ml_covariance_agg`, `ml_estimate_bandwidth_agg`, `ml_multiple_impute_agg` (aregImpute-style), `ml_spectral_embedding_agg`.
- **Runtime:** fits share one thread pool sized to DuckDB's `threads` (`anofox_ml_threads`). Seeded models are identical whatever the thread count. Per-group memory is capped with `anofox_ml_max_fit_values`.

### Known gaps
See the tracker #8. Some items wait on anofox-ml itself (sipemu/anofox-ml#125): native `predict_log_proba` (currently computed as `ln(predict_proba)`), `kneighbors`, `partial_fit`, stacking and voting, and TPE tuning.

[0.1.0]: https://github.com/DataZooDE/anofox-ml/releases/tag/v0.1.0
