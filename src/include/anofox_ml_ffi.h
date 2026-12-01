// C ABI of the anofox_ml_ffi Rust crate (crates/anofox-ml-ffi).
// Every function returns NULL on success or an error message that must be
// released with anofox_ml_free_string.
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint8_t *data;
    size_t len;
} AnofoxMlBytes;

typedef struct {
    double *data;
    size_t len;
} AnofoxMlDoubles;

typedef struct {
    char **data;
    size_t len;
} AnofoxMlStrings;

// Fit `kind` with JSON `params` (may be NULL) on row-major x (n_rows x n_cols);
// y and w hold n_rows doubles or are NULL. The fit uses up to `threads`
// threads of a shared pool (0 or 1 = sequential). `out` receives the BLOB.
char *anofox_ml_fit(const char *kind, const char *params, const double *x, size_t n_rows, size_t n_cols,
                    const double *y, const double *w, size_t threads, AnofoxMlBytes *out);

// anofox_ml_fit for a classifier on string labels y (n_rows strings); the
// labels are stored in the BLOB.
char *anofox_ml_fit_labels(const char *kind, const char *params, const double *x, size_t n_rows, size_t n_cols,
                           const char *const *y, const double *w, size_t threads, AnofoxMlBytes *out);

typedef struct {
    char *kind;
    size_t n_features;
    AnofoxMlDoubles classes; // data is NULL when the model has no classes
    char *capabilities;      // supported methods separated by '\n'
    char *params;            // JSON
    uint32_t format_version;
    char *crate_version;
    AnofoxMlStrings labels; // string class labels (len 0 unless fitted on labels)
    double n_iter;          // training statistics, NaN where the model has none
    double inertia;
    double oob_score;
} AnofoxMlModelInfo;

// Predict n_rows rows of x; `out` receives one class label per row (the
// number as text for models without string labels).
char *anofox_ml_predict_labels(const uint8_t *model, size_t model_len, const double *x, size_t n_rows, size_t n_cols,
                               AnofoxMlStrings *out);

// Predict n_rows rows of x with a model BLOB; `out` receives n_rows doubles.
char *anofox_ml_predict(const uint8_t *model, size_t model_len, const double *x, size_t n_rows, size_t n_cols,
                        AnofoxMlDoubles *out);

// Apply `method` (predict, predict_std, predict_proba, decision_function, transform,
// transform_y, inverse_transform, score_samples, staged_predict) to n_rows
// rows of x (of Y for transform_y); `out` receives
// n_rows * out_cols doubles, row-major.
char *anofox_ml_apply(const uint8_t *model, size_t model_len, const char *method, const double *x, size_t n_rows,
                      size_t n_cols, AnofoxMlDoubles *out, size_t *out_cols);

// Fit `kind` (with `y`, `w` when non-NULL) and run the first supported of the
// comma-separated `methods` (e.g. "labels,predict") on the training rows; the
// model is not kept.
char *anofox_ml_fit_apply(const char *kind, const char *params, const double *x, size_t n_rows, size_t n_cols,
                          const double *y, const double *w, const char *methods, size_t threads,
                          AnofoxMlDoubles *out, size_t *out_cols);

// Metric `name` (r2, f1, roc_auc, ...) with JSON `options` (may be NULL) on n
// rows: y_true holds n doubles, y_pred n * n_cols (row-major), w n or NULL.
char *anofox_ml_metric(const char *name, const char *options, const double *y_true, const double *y_pred, size_t n,
                       size_t n_cols, const double *w, double *out);

// Cross-validation splits of n rows (in the caller's order): every
// (row, split, test) entry. y (NaN = missing) and groups (UINT64_MAX =
// missing) may be NULL when the method doesn't use them.
typedef struct {
    uint64_t *row;
    uint32_t *split;
    uint8_t *test;
    int32_t *path; // backtest path of a combinatorial-purged test entry, else -1
    size_t len;
} AnofoxMlSplits;
char *anofox_ml_cv_splits(const char *method, const char *options, size_t n, const double *y, const uint64_t *groups,
                          AnofoxMlSplits *out);
// Purged splits (purged_kfold, combinatorial_purged) of n rows in time order
// whose labels span [t_start[i], t_end[i]].
char *anofox_ml_purged_cv_splits(const char *method, const char *options, size_t n, const double *t_start,
                                 const double *t_end, AnofoxMlSplits *out);
// Spatial splits (spatial_block_kfold, kfold, buffered_loo; optional buffer)
// of n rows with n x d row-major coordinates.
char *anofox_ml_spatial_cv_splits(const char *method, const char *options, size_t n, size_t d, const double *coords,
                                  AnofoxMlSplits *out);
void anofox_ml_free_splits(AnofoxMlSplits s);

// anofox_ml_metric on string labels (y_true, y_pred hold n strings each).
char *anofox_ml_metric_labels(const char *name, const char *options, const char *const *y_true,
                              const char *const *y_pred, size_t n, const double *w, double *out);

// Table-valued metric `name` (confusion_matrix, classification_report,
// roc_curve, precision_recall_curve) on n numeric rows: `labels` receives
// the class labels as text (empty for the curves), `values` an
// n_rows * cols row-major table. Free both.
char *anofox_ml_metric_table(const char *name, const char *options, const double *y_true, const double *y_pred,
                             size_t n, const double *w, AnofoxMlStrings *labels, AnofoxMlDoubles *values,
                             size_t *cols);

// anofox_ml_metric_table on string class labels (confusion_matrix,
// classification_report).
char *anofox_ml_metric_table_labels(const char *name, const char *options, const char *const *y_true,
                                    const char *const *y_pred, size_t n, const double *w, AnofoxMlStrings *labels,
                                    AnofoxMlDoubles *values, size_t *cols);

// Split conformal prediction: calibrate a model BLOB on held-out rows (y as
// doubles, or string labels for a model fitted on labels); `out` receives the
// calibrated BLOB. Intervals: n_rows x 2 doubles (lower, upper). Sets: the
// members of each row's set one row after the other, and each set's size.
char *anofox_ml_conformalize(const uint8_t *model, size_t model_len, const double *x, size_t n_rows, size_t n_cols,
                             const double *y, AnofoxMlBytes *out);
char *anofox_ml_conformalize_labels(const uint8_t *model, size_t model_len, const double *x, size_t n_rows,
                                    size_t n_cols, const char *const *y, AnofoxMlBytes *out);
char *anofox_ml_predict_interval(const uint8_t *model, size_t model_len, const double *x, size_t n_rows,
                                 size_t n_cols, double alpha, AnofoxMlDoubles *out);
char *anofox_ml_predict_set(const uint8_t *model, size_t model_len, const double *x, size_t n_rows, size_t n_cols,
                            double alpha, AnofoxMlStrings *labels, AnofoxMlDoubles *lengths);

// Permutation importance of a model on n_rows rows (y as doubles, or y_labels
// for a model fitted on string labels; the other NULL). `out` receives
// n_cols x 2 doubles: mean and std of the metric drop per feature.
char *anofox_ml_permutation_importance(const uint8_t *model, size_t model_len, const double *x, size_t n_rows,
                                       size_t n_cols, const double *y, const char *const *y_labels,
                                       const char *options, AnofoxMlDoubles *out);

// scikit-learn HashingVectorizer of one document into n_features buckets:
// dense -> n_features values; sparse -> the nnz buckets (0-based) then their values.
char *anofox_ml_hashing_vectorize(const char *text, size_t n_features, const char *options, bool dense,
                                  AnofoxMlDoubles *out);

// Categorical encoders (OneHotEncoder, OrdinalEncoder) on VARCHAR features:
// fit on n_rows x n_cols strings (row-major), encode into n_rows x out_cols.
char *anofox_ml_fit_encoder(const char *kind, const char *params, const char *const *x, size_t n_rows,
                            size_t n_cols, AnofoxMlBytes *out);
char *anofox_ml_encode(const uint8_t *model, size_t model_len, const char *const *x, size_t n_rows, size_t n_cols,
                       AnofoxMlDoubles *out, size_t *out_cols);

// Table statistics of n x d row-major x: "mutual_info" (with y doubles or
// y_labels strings; d values), "covariance" (d * d values + shrinkage),
// "bandwidth" (1 value).
char *anofox_ml_stat(const char *name, const char *options, const double *x, size_t n, size_t d, const double *y,
                     const char *const *y_labels, AnofoxMlDoubles *out);
// Multiple imputation (Hmisc aregImpute) of n_rows x n_cols row-major x
// (NaN = missing): `out` receives n_impute completed copies one after another.
char *anofox_ml_multiple_impute(const char *options, const double *x, size_t n_rows, size_t n_cols,
                                AnofoxMlDoubles *out, size_t *n_impute);
// Hyperparameter search (grid / random) with k-fold CV; y as doubles or
// y_labels as strings (the other NULL). Release with anofox_ml_free_tune_result.
typedef struct {
    char *best_params; // JSON
    double best_score;
    AnofoxMlBytes model; // refitted on all rows
    char *trials;        // JSON array
} AnofoxMlTuneResult;
char *anofox_ml_tune(const char *kind, const char *space, const char *options, const double *x, size_t n_rows,
                     size_t n_cols, const double *y, const char *const *y_labels, size_t threads,
                     AnofoxMlTuneResult *out);
void anofox_ml_free_tune_result(AnofoxMlTuneResult r);

// Recursive feature elimination (scikit-learn's RFE): support / ranking per
// feature (n_cols each) and the model fitted on the selected features.
typedef struct {
    AnofoxMlDoubles support; // 1 = selected
    AnofoxMlDoubles ranking; // 1 = selected, then 2, 3, ... (last dropped = 2)
    AnofoxMlBytes model;
} AnofoxMlRfeResult;
char *anofox_ml_rfe(const char *kind, const char *params, const char *options, const double *x, size_t n_rows,
                    size_t n_cols, const double *y, const char *const *y_labels, size_t threads, AnofoxMlRfeResult *out);

// Model selection `method` (learning_curve, validation_curve,
// permutation_test, nested_cv, bootstrap_validate) for `kind` on n_rows x
// n_cols rows: y holds doubles, or y_labels strings (the other NULL);
// params / options are JSON (may be NULL). `texts` receives one string per
// result row (parameters as JSON, or none), `values` the row-major table
// and `cols` its width. Free both.
char *anofox_ml_select(const char *method, const char *kind, const char *params, const char *options, const double *x,
                       size_t n_rows, size_t n_cols, const double *y, const char *const *y_labels, size_t threads,
                       AnofoxMlStrings *texts, AnofoxMlDoubles *values, size_t *cols);
void anofox_ml_free_rfe_result(AnofoxMlRfeResult r);

// A fitted array (first of the comma-separated keys found in the fitted
// state): rows x cols doubles, row-major. The key "feature_importances"
// calls the model's feature_importances method.
char *anofox_ml_model_array(const uint8_t *model, size_t model_len, const char *keys, AnofoxMlDoubles *out,
                            size_t *rows, size_t *cols);

// Spectral embedding of a graph of n nodes from m weighted edges (both
// directions added): out receives n x out_cols doubles.
char *anofox_ml_spectral_embedding(const char *options, size_t n, const uint64_t *src, const uint64_t *dst,
                                   const double *w, size_t m, AnofoxMlDoubles *out, size_t *out_cols);

char *anofox_ml_model_info(const uint8_t *model, size_t model_len, AnofoxMlModelInfo *out);

// Fit with an explicit validation set for early stopping: rows with
// validation[i] != 0 validate, the others train. The target is y (doubles),
// or the string labels y_labels when y is NULL; w may be NULL.
char *anofox_ml_fit_validation(const char *kind, const char *params, const double *x, size_t n_rows, size_t n_cols,
                               const double *y, const char *const *y_labels, const double *w,
                               const uint8_t *validation, size_t threads, AnofoxMlBytes *out);

// anofox_ml_fit with an offset per row on the link scale (offset: n_rows
// doubles; the GLMs, e.g. ln(exposure) for a log link); y is required.
char *anofox_ml_fit_offset(const char *kind, const char *params, const double *x, size_t n_rows, size_t n_cols,
                           const double *y, const double *w, const double *offset, size_t threads,
                           AnofoxMlBytes *out);

// anofox_ml_fit with a query id per row (group: n_rows doubles) for the
// ranking objectives (fit_with_group); y is required.
char *anofox_ml_fit_group(const char *kind, const char *params, const double *x, size_t n_rows, size_t n_cols,
                          const double *y, const double *w, const double *group, size_t threads, AnofoxMlBytes *out);

// anofox_ml_fit with text and embedding columns besides x (CatBoost's
// text_features / embedding_features). y holds n_rows doubles, or (y NULL)
// labels holds n_rows string targets; text holds n_rows * n_text strings,
// row-major; emb holds n_rows * sum(dims) doubles, row-major, a row's
// embedding columns one after the other; dims holds the n_emb widths.
char *anofox_ml_fit_features(const char *kind, const char *params, const double *x, size_t n_rows, size_t n_cols,
                             const double *y, const char *const *labels, const double *w, const char *const *text,
                             size_t n_text, const double *emb, const size_t *dims, size_t n_emb, size_t threads,
                             AnofoxMlBytes *out);

// Apply `method` (predict or predict_proba) of a model fitted with
// anofox_ml_fit_features to n_rows rows of x with their text and embedding
// columns (laid out as for the fit); `out` receives n_rows * out_cols doubles.
char *anofox_ml_apply_features(const uint8_t *model, size_t model_len, const char *method, const double *x,
                               size_t n_rows, size_t n_cols, const char *const *text, size_t n_text,
                               const double *emb, const size_t *dims, size_t n_emb, AnofoxMlDoubles *out,
                               size_t *out_cols);

// anofox_ml_apply_features with predict, returning class labels as strings.
char *anofox_ml_predict_labels_features(const uint8_t *model, size_t model_len, const double *x, size_t n_rows,
                                        size_t n_cols, const char *const *text, size_t n_text, const double *emb,
                                        const size_t *dims, size_t n_emb, AnofoxMlStrings *out);

// Predict n_rows rows of x with an offset per row on the link scale (the
// GLMs); `out` receives n_rows doubles.
char *anofox_ml_predict_offset(const uint8_t *model, size_t model_len, const double *x, size_t n_rows,
                               size_t n_cols, const double *offset, AnofoxMlDoubles *out);

// Fit a text kind (CountVectorizer, TfidfVectorizer, HashingVectorizer) on
// n_docs documents; `out` receives the BLOB.
char *anofox_ml_fit_text(const char *kind, const char *params, const char *const *docs, size_t n_docs, size_t threads,
                         AnofoxMlBytes *out);

// Encode n_docs documents with a fitted text kind; `out` receives
// n_docs * out_cols doubles, row-major.
char *anofox_ml_transform_text(const uint8_t *model, size_t model_len, const char *const *docs, size_t n_docs,
                               AnofoxMlDoubles *out, size_t *out_cols);

// Continue training a fitted model on n_rows new rows (warm start of the
// boosting kinds), after merging the JSON params; targets y (doubles), or
// the model's string labels y_labels when y is NULL.
char *anofox_ml_warm_start(const uint8_t *model, size_t model_len, const char *params, const double *x,
                           size_t n_rows, size_t n_cols, const double *y, const char *const *y_labels, size_t threads,
                           AnofoxMlBytes *out);

// The k nearest training rows of each of n_rows rows of x (kNN kinds; k = 0:
// the model's n_neighbors): dist / idx receive n_rows * k_out values,
// row-major, nearest first; idx are 0-based training-row positions.
char *anofox_ml_kneighbors(const uint8_t *model, size_t model_len, const double *x, size_t n_rows, size_t n_cols,
                           size_t k, AnofoxMlDoubles *dist, AnofoxMlDoubles *idx, size_t *k_out);

// Fold n_rows new rows into a fitted model as one more batch (partial_fit:
// naive Bayes, SGD, PassiveAggressive, MLP, scalers, IncrementalPca), after
// merging the JSON params; targets y, string labels y_labels (y NULL), or
// none (both NULL) for the unsupervised kinds.
char *anofox_ml_partial_fit(const uint8_t *model, size_t model_len, const char *params, const double *x,
                            size_t n_rows, size_t n_cols, const double *y, const char *const *y_labels, size_t threads,
                            AnofoxMlBytes *out);

// Whether `kind` fits on unlabelled rows (semi-supervised kinds): ml_fit_agg
// then passes rows with a NULL target as y = -1, or as a NULL label.
bool anofox_ml_accepts_unlabelled(const char *kind);

char *anofox_ml_kinds(char **out);
char *anofox_ml_kind_capabilities(const char *kind, char **out);   // methods separated by '\n'                                   // kinds separated by '\n'
char *anofox_ml_default_params(const char *kind, char **out);        // JSON
char *anofox_ml_estimators_json(char **out);                         // [{kind, default_params}]
// A model-level output (oob_prediction, oob_decision_function,
// log_marginal_likelihood, or sample: n draws from seed); `out` receives
// the row-major values and `out_cols` their width.
char *anofox_ml_model_output(const uint8_t *model, size_t model_len, const char *method, size_t n, uint64_t seed,
                             AnofoxMlDoubles *out, size_t *out_cols);

// An output over all n_rows rows of x at once (bic, aic, perplexity: 1 x 1;
// predict_cov: n x n; sample_y: n x n_samples); options JSON may be NULL.
char *anofox_ml_rows_output(const uint8_t *model, size_t model_len, const char *method, const double *x,
                            size_t n_rows, size_t n_cols, const char *options, AnofoxMlDoubles *out,
                            size_t *out_cols);

// Training rows within `radius` (NaN: the fitted radius) of each row of x:
// `counts` gets n_rows counts; `dist` / `idx` all rows' neighbours in turn.
char *anofox_ml_radius_neighbors(const uint8_t *model, size_t model_len, const double *x, size_t n_rows,
                                 size_t n_cols, double radius, AnofoxMlDoubles *counts, AnofoxMlDoubles *dist,
                                 AnofoxMlDoubles *idx);

// Output feature names; `names` (n_names strings) may be NULL for x0, x1, ...
char *anofox_ml_feature_names_out(const uint8_t *model, size_t model_len, const char *const *names, size_t n_names,
                                  AnofoxMlStrings *out);

// The registry bytes of a model BLOB (DynModel::to_bytes: loadable in Rust
// with anofox_ml_registry::load(kind, bytes)). Free `out`.
char *anofox_ml_model_export(const uint8_t *model, size_t model_len, AnofoxMlBytes *out);

// A model BLOB from registry bytes of `kind` with n_features features;
// `classes` (doubles) or `labels` (sorted strings), n_classes each, give a
// classifier's classes and may be NULL. Free `out`.
char *anofox_ml_model_import(const char *kind, const uint8_t *bytes, size_t len, size_t n_features,
                             const double *classes, const char *const *labels, size_t n_classes, AnofoxMlBytes *out);

char *anofox_ml_model_kind(const uint8_t *model, size_t model_len, char **out);
char *anofox_ml_model_fitted(const uint8_t *model, size_t model_len, char **out); // fitted state as JSON
const char *anofox_ml_ffi_version(void);

// Called once at extension load (sets up the thread pool on wasm).
void anofox_ml_init(void);

void anofox_ml_free_string(char *s);
void anofox_ml_free_bytes(AnofoxMlBytes b);
void anofox_ml_free_doubles(AnofoxMlDoubles d);
void anofox_ml_free_strings(AnofoxMlStrings s);
void anofox_ml_free_model_info(AnofoxMlModelInfo info);

#ifdef __cplusplus
}
#endif
