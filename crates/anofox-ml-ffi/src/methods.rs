//! Registry methods of anofox-ml 0.8 that are not a per-row prediction
//! (#111): model-level outputs (out-of-bag predictions, a Gaussian
//! process's log-marginal likelihood, draws from a fitted density), outputs
//! over a whole set of rows (BIC / AIC, perplexity, a Gaussian process's
//! joint posterior covariance and draws), radius neighbours and output
//! feature names.

use std::ffi::c_char;

use serde::Deserialize;

use crate::{
    err, flatten, into_doubles, into_strings, matrix, on_worker, require_method, str_arg, strings,
    with_model, AnofoxMlDoubles, AnofoxMlStrings,
};

/// A model-level output of `blob`: `oob_prediction`, `oob_decision_function`,
/// `log_marginal_likelihood` (1 × 1) or `sample` (`n` draws, `seed`).
fn model_output(
    blob: &[u8],
    method: &str,
    n: usize,
    seed: u64,
) -> Result<(Vec<f64>, usize), String> {
    with_model(blob, |meta, model| {
        let cap = match method {
            "log_marginal_likelihood" => "log_marginal_likelihood_value",
            m => m,
        };
        require_method(&meta.kind, model, cap)?;
        let out = on_worker(|| match method {
            "oob_prediction" => model.oob_prediction(),
            "oob_decision_function" => model.oob_decision_function(),
            "log_marginal_likelihood" => model
                .log_marginal_likelihood_value()
                .map(|v| ndarray::arr1(&[v]).into()),
            "sample" => model.sample(n, seed),
            _ => Err(anofox_ml_core::RustMlError::InvalidParameter(format!(
                "unknown method '{method}'"
            ))),
        });
        Ok(flatten(out.map_err(|e| e.to_string())?))
    })
}

#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct RowsOptions {
    /// sample_y: draws per row (default 1).
    n_samples: Option<usize>,
    seed: Option<u64>,
}

/// An output of `blob` over all rows of `x` at once: `bic`, `aic`,
/// `perplexity` (1 × 1), `predict_cov` (n × n) or `sample_y`
/// (n × n_samples).
fn rows_output(
    blob: &[u8],
    method: &str,
    x: ndarray::ArrayView2<f64>,
    options: &str,
) -> Result<(Vec<f64>, usize), String> {
    let o: RowsOptions = if options.trim().is_empty() {
        RowsOptions::default()
    } else {
        serde_json::from_str(options).map_err(|e| format!("invalid options JSON: {e}"))?
    };
    with_model(blob, |meta, model| {
        require_method(&meta.kind, model, method)?;
        crate::check_width(meta, x)?;
        let scalar = |v: anofox_ml_core::Result<f64>| v.map(|v| ndarray::arr1(&[v]).into());
        let out = on_worker(|| match method {
            "bic" => scalar(model.bic(x)),
            "aic" => scalar(model.aic(x)),
            "perplexity" => scalar(model.perplexity(x)),
            "predict_cov" => model.predict_cov(x),
            "sample_y" => model.sample_y(x, o.n_samples.unwrap_or(1), o.seed.unwrap_or(0)),
            _ => Err(anofox_ml_core::RustMlError::InvalidParameter(format!(
                "unknown method '{method}'"
            ))),
        });
        let (v, cols) = flatten(out.map_err(|e| e.to_string())?);
        // sample_y of one draw comes back as a vector: one column per row.
        Ok(
            if method == "sample_y" && cols == 1 && o.n_samples.unwrap_or(1) > 1 {
                (v, x.nrows())
            } else {
                (v, cols)
            },
        )
    })
}

unsafe fn doubles_out(
    r: std::thread::Result<Result<(Vec<f64>, usize), String>>,
    out: *mut AnofoxMlDoubles,
    out_cols: *mut usize,
    what: &str,
) -> *mut c_char {
    match r {
        Ok(Ok((v, cols))) => {
            *out = into_doubles(v);
            *out_cols = cols;
            std::ptr::null_mut()
        }
        Ok(Err(e)) => err(e),
        Err(p) => err(crate::panic_message(what, p)),
    }
}

/// A model-level output of a model BLOB ([`model_output`]); `out` receives
/// the row-major values, `out_cols` their width.
///
/// # Safety
/// `model` holds `model_len` bytes; `method` is NUL-terminated; the outputs
/// are writable.
#[no_mangle]
pub unsafe extern "C" fn anofox_ml_model_output(
    model: *const u8,
    model_len: usize,
    method: *const c_char,
    n: usize,
    seed: u64,
    out: *mut AnofoxMlDoubles,
    out_cols: *mut usize,
) -> *mut c_char {
    let run = || -> Result<(Vec<f64>, usize), String> {
        if model.is_null() {
            return Err("model is NULL".into());
        }
        let method = str_arg(method, "method")?;
        model_output(
            std::slice::from_raw_parts(model, model_len),
            method,
            n,
            seed,
        )
    };
    doubles_out(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)),
        out,
        out_cols,
        "while reading the model",
    )
}

/// An output of a model BLOB over all `n_rows` rows of `x` at once
/// ([`rows_output`]); `options` is JSON (may be NULL).
///
/// # Safety
/// As [`anofox_ml_model_output`]; `x` holds `n_rows * n_cols` doubles.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn anofox_ml_rows_output(
    model: *const u8,
    model_len: usize,
    method: *const c_char,
    x: *const f64,
    n_rows: usize,
    n_cols: usize,
    options: *const c_char,
    out: *mut AnofoxMlDoubles,
    out_cols: *mut usize,
) -> *mut c_char {
    let run = || -> Result<(Vec<f64>, usize), String> {
        if model.is_null() {
            return Err("model is NULL".into());
        }
        let method = str_arg(method, "method")?;
        let options = if options.is_null() {
            ""
        } else {
            str_arg(options, "options")?
        };
        let x = matrix(x, n_rows, n_cols)?;
        rows_output(
            std::slice::from_raw_parts(model, model_len),
            method,
            x,
            options,
        )
    };
    doubles_out(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)),
        out,
        out_cols,
        "while predicting",
    )
}

/// Training rows within `radius` (NaN: the model's fitted radius) of every
/// row of `x`, nearest first. `counts` receives `n_rows` neighbour counts;
/// `dist` and `idx` the neighbours of all rows, one after the other (`idx`
/// 0-based training-row positions).
///
/// # Safety
/// As [`anofox_ml_rows_output`]; the outputs are writable.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn anofox_ml_radius_neighbors(
    model: *const u8,
    model_len: usize,
    x: *const f64,
    n_rows: usize,
    n_cols: usize,
    radius: f64,
    counts: *mut AnofoxMlDoubles,
    dist: *mut AnofoxMlDoubles,
    idx: *mut AnofoxMlDoubles,
) -> *mut c_char {
    type Out = (Vec<f64>, Vec<f64>, Vec<f64>);
    let run = || -> Result<Out, String> {
        if model.is_null() {
            return Err("model is NULL".into());
        }
        let blob = std::slice::from_raw_parts(model, model_len);
        let x = matrix(x, n_rows, n_cols)?;
        with_model(blob, |meta, model| {
            require_method(&meta.kind, model, "radius_neighbors")?;
            crate::check_width(meta, x)?;
            let r = (!radius.is_nan()).then_some(radius);
            let found = on_worker(|| model.radius_neighbors(x, r)).map_err(|e| e.to_string())?;
            let mut out: Out = (Vec::new(), Vec::new(), Vec::new());
            for (d, i) in found {
                out.0.push(d.len() as f64);
                out.1.extend(d);
                out.2.extend(i.iter().map(|&v| v as f64));
            }
            Ok(out)
        })
    };
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)) {
        Ok(Ok((c, d, i))) => {
            *counts = into_doubles(c);
            *dist = into_doubles(d);
            *idx = into_doubles(i);
            std::ptr::null_mut()
        }
        Ok(Err(e)) => err(e),
        Err(p) => err(crate::panic_message("while searching neighbours", p)),
    }
}

/// Output feature names of a model BLOB (sklearn's `get_feature_names_out`);
/// `names` holds `n_names` input names, or is NULL for `x0`, `x1`, ...
///
/// # Safety
/// `model` holds `model_len` bytes; `names` holds `n_names` NUL-terminated
/// strings or is NULL; release `out` with [`crate::anofox_ml_free_strings`].
#[no_mangle]
pub unsafe extern "C" fn anofox_ml_feature_names_out(
    model: *const u8,
    model_len: usize,
    names: *const *const c_char,
    n_names: usize,
    out: *mut AnofoxMlStrings,
) -> *mut c_char {
    let run = || -> Result<Vec<String>, String> {
        if model.is_null() {
            return Err("model is NULL".into());
        }
        let input: Option<Vec<String>> = if names.is_null() {
            None
        } else {
            Some(
                strings(names, n_names, "input names")?
                    .into_iter()
                    .map(String::from)
                    .collect(),
            )
        };
        with_model(
            std::slice::from_raw_parts(model, model_len),
            |meta, model| {
                require_method(&meta.kind, model, "feature_names_out")?;
                if let Some(n) = &input {
                    if n.len() != meta.n_features {
                        return Err(format!(
                            "{} was fitted on {} features, got {} names",
                            meta.kind,
                            meta.n_features,
                            n.len()
                        ));
                    }
                }
                model
                    .feature_names_out(input.as_deref())
                    .map_err(|e| e.to_string())
            },
        )
    };
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)) {
        Ok(Ok(v)) => {
            *out = into_strings(&v);
            std::ptr::null_mut()
        }
        Ok(Err(e)) => err(e),
        Err(p) => err(crate::panic_message("while naming features", p)),
    }
}
