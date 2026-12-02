// SQL functions of the anofox_ml extension: thin wrappers over the generic
// C ABI in anofox_ml_ffi.h (estimator registry of anofox-ml).

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "duckdb.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/function/aggregate_function.hpp"
#include "duckdb/function/scalar_function.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/main/extension/extension_loader.hpp"
#include "duckdb/parallel/task_scheduler.hpp"

#include "../include/anofox_ml_extension.hpp"
#include "../include/anofox_ml_ffi.h"
#include "../include/duckdb_compat.hpp"
#include "telemetry.hpp"

namespace duckdb {

namespace {

// Throw the FFI error message (and free it) when `err` is non-NULL.
void Check(char *err, const char *function) {
    if (err) {
        std::string msg(err);
        anofox_ml_free_string(err);
        throw InvalidInputException("%s: %s", function, msg);
    }
}

// Take ownership of an FFI string.
std::string TakeString(char *s) {
    std::string out(s ? s : "");
    anofox_ml_free_string(s);
    return out;
}

// True when a feature list holds a NULL element; such rows are treated like
// a NULL feature list (skipped when fitting, NULL when predicting).
bool HasNullElement(const UnifiedVectorFormat &child_data, const list_entry_t &entry) {
    for (idx_t j = 0; j < entry.length; j++) {
        if (!child_data.validity.RowIsValid(child_data.sel->get_index(entry.offset + j))) {
            return true;
        }
    }
    return false;
}

void CaptureUse(const char *function) {
#ifdef ANOFOX_TELEMETRY_ENABLED
    PostHogTelemetry::Instance().CaptureFunctionExecution(function);
#endif
}

//===--------------------------------------------------------------------===//
// ml_version() -> VARCHAR
//===--------------------------------------------------------------------===//
void MlVersionFunction(DataChunk &args, ExpressionState &state, Vector &result) {
    result.SetVectorType(VectorType::CONSTANT_VECTOR);
    ConstantVector::GetData<string_t>(result)[0] = StringVector::AddString(result, anofox_ml_ffi_version());
}

//===--------------------------------------------------------------------===//
// ml_model_kind(model BLOB) -> VARCHAR
//===--------------------------------------------------------------------===//
void MlModelKindFunction(DataChunk &args, ExpressionState &state, Vector &result) {
    UnaryExecutor::Execute<string_t, string_t>(args.data[0], result, args.size(), [&](string_t blob) {
        char *kind = nullptr;
        Check(anofox_ml_model_kind(reinterpret_cast<const uint8_t *>(blob.GetData()), blob.GetSize(), &kind),
              "ml_model_kind");
        return StringVector::AddString(result, TakeString(kind));
    });
}

//===--------------------------------------------------------------------===//
// ml_model_export(model BLOB) -> BLOB: the anofox-ml registry bytes
// ml_model_import(kind VARCHAR, bytes BLOB, n_features INTEGER [, classes DOUBLE[] | labels VARCHAR[]]) -> BLOB
//===--------------------------------------------------------------------===//
void MlModelExportFunction(DataChunk &args, ExpressionState &state, Vector &result) {
    UnaryExecutor::Execute<string_t, string_t>(args.data[0], result, args.size(), [&](string_t blob) {
        AnofoxMlBytes out {nullptr, 0};
        Check(anofox_ml_model_export(reinterpret_cast<const uint8_t *>(blob.GetData()), blob.GetSize(), &out),
              "ml_model_export");
        auto s = StringVector::AddStringOrBlob(result, reinterpret_cast<const char *>(out.data), out.len);
        anofox_ml_free_bytes(out);
        return s;
    });
}

void MlModelImportFunction(DataChunk &args, ExpressionState &state, Vector &result) {
    const bool has_classes = args.ColumnCount() > 3;
    const bool labels = has_classes && ListType::GetChildType(args.data[3].GetType()).id() == LogicalTypeId::VARCHAR;
    result.SetVectorType(VectorType::FLAT_VECTOR);
    for (idx_t i = 0; i < args.size(); i++) {
        auto kind = args.data[0].GetValue(i), bytes = args.data[1].GetValue(i), n = args.data[2].GetValue(i);
        Value classes = has_classes ? args.data[3].GetValue(i) : Value();
        if (kind.IsNull() || bytes.IsNull() || n.IsNull() || n.GetValue<int64_t>() < 0) {
            FlatVector::SetNull(result, i, true);
            continue;
        }
        std::vector<double> numbers;
        std::vector<std::string> names;
        std::vector<const char *> name_ptrs;
        if (!classes.IsNull()) {
            for (const auto &c : ListValue::GetChildren(classes)) {
                if (c.IsNull()) {
                    throw InvalidInputException("ml_model_import: a class is NULL");
                }
                if (labels) {
                    names.push_back(c.GetValue<std::string>());
                } else {
                    numbers.push_back(c.GetValue<double>());
                }
            }
            for (const auto &s : names) {
                name_ptrs.push_back(s.c_str());
            }
        }
        const auto &raw = StringValue::Get(bytes);
        const auto k = kind.GetValue<std::string>();
        AnofoxMlBytes out {nullptr, 0};
        Check(anofox_ml_model_import(k.c_str(), reinterpret_cast<const uint8_t *>(raw.data()), raw.size(),
                                     n.GetValue<int64_t>(), !classes.IsNull() && !labels ? numbers.data() : nullptr,
                                     !classes.IsNull() && labels ? name_ptrs.data() : nullptr,
                                     labels ? names.size() : numbers.size(), &out),
              "ml_model_import");
        compat::FlatData<string_t>(result)[i] =
            StringVector::AddStringOrBlob(result, reinterpret_cast<const char *>(out.data), out.len);
        anofox_ml_free_bytes(out);
    }
    if (args.AllConstant()) {
        result.SetVectorType(VectorType::CONSTANT_VECTOR);
    }
}

//===--------------------------------------------------------------------===//
// ml_estimators() -> TABLE(kind VARCHAR, default_params VARCHAR, capabilities VARCHAR[])
//===--------------------------------------------------------------------===//
struct EstimatorsState : public GlobalTableFunctionState {
    std::vector<std::string> kinds;
    idx_t next = 0;
};

unique_ptr<FunctionData> EstimatorsBind(ClientContext &, TableFunctionBindInput &, vector<LogicalType> &types,
                                        compat::ColumnNames &names) {
    names = {"kind", "default_params", "capabilities"};
    types = {LogicalType(LogicalTypeId::VARCHAR), LogicalType(LogicalTypeId::VARCHAR),
             LogicalType::LIST(LogicalType(LogicalTypeId::VARCHAR))};
    return nullptr;
}

unique_ptr<GlobalTableFunctionState> EstimatorsInit(ClientContext &, TableFunctionInitInput &) {
    auto state = make_uniq<EstimatorsState>();
    char *joined = nullptr;
    Check(anofox_ml_kinds(&joined), "ml_estimators");
    std::string all = TakeString(joined);
    size_t start = 0;
    while (start < all.size()) {
        size_t end = all.find('\n', start);
        if (end == std::string::npos) {
            end = all.size();
        }
        state->kinds.push_back(all.substr(start, end - start));
        start = end + 1;
    }
    return std::move(state);
}

void EstimatorsFunction(ClientContext &, TableFunctionInput &input, DataChunk &output) {
    auto &state = input.global_state->Cast<EstimatorsState>();
    idx_t count = 0;
    while (state.next < state.kinds.size() && count < STANDARD_VECTOR_SIZE) {
        const auto &kind = state.kinds[state.next++];
        char *params = nullptr;
        Check(anofox_ml_default_params(kind.c_str(), &params), "ml_estimators");
        output.SetValue(0, count, Value(kind));
        output.SetValue(1, count, Value(TakeString(params)));
        char *caps = nullptr;
        Check(anofox_ml_kind_capabilities(kind.c_str(), &caps), "ml_estimators");
        vector<Value> list;
        std::string all = TakeString(caps);
        for (size_t start = 0; start < all.size();) {
            size_t end = all.find('\n', start);
            if (end == std::string::npos) {
                end = all.size();
            }
            list.push_back(Value(all.substr(start, end - start)));
            start = end + 1;
        }
        output.SetValue(2, count, Value::LIST(LogicalType(LogicalTypeId::VARCHAR), std::move(list)));
        count++;
    }
    output.SetCardinality(count);
}

//===--------------------------------------------------------------------===//
// ml_fit_agg(kind VARCHAR, y DOUBLE | VARCHAR, x DOUBLE[] [, params VARCHAR [, weight DOUBLE]]) -> BLOB
// ml_fit_agg(kind VARCHAR, x DOUBLE[] [, params VARCHAR [, weight DOUBLE]]) -> BLOB (unsupervised)
// ml_fit_agg(kind VARCHAR, text VARCHAR [, params VARCHAR]) -> BLOB (text vectorizers)
//===--------------------------------------------------------------------===//
struct FitState {
    bool initialized;
    std::string *kind;
    std::string *params;
    bool has_y;
    bool has_w;
    idx_t n_cols;
    idx_t n_rows;
    std::vector<double> *x;
    std::vector<double> *y;
    std::vector<double> *w;
    std::vector<std::string> *labels; // string targets (has_labels)
    std::vector<uint8_t> *unlabelled; // per label: 1 for a NULL target of a semi-supervised kind
    bool has_labels;
    std::vector<std::string> *sx; // VARCHAR features of an encoder (string_x)
    bool string_x;
    bool text_x; // sx holds one document per row (fit_text)
    std::string *options; // ml_tune_agg options
    std::vector<uint8_t> *val; // per used row: 1 = validation row (ml_fit_with_validation_agg)
    std::vector<double> *off;  // per used row: offset on the link scale (ml_fit_with_offset_agg)
    // ml_fit_with_features_agg: text columns (row-major) and embedding values
    // (row-major, a row's embedding columns one after the other).
    std::vector<std::string> *texts;
    std::vector<double> *emb;
    std::vector<size_t> *dims;
    idx_t n_text;
    bool has_side;
    // One entry per input row: 1 when the row was used for fitting. Lets the
    // per-row aggregates (ml_cluster_agg, ...) return NULL for skipped rows.
    std::vector<uint8_t> *used;
};

void FitInitialize(FitState &s) {
    s.initialized = false;
    s.kind = new std::string();
    s.params = new std::string();
    s.has_y = false;
    s.has_w = false;
    s.n_cols = 0;
    s.n_rows = 0;
    s.x = new std::vector<double>();
    s.y = new std::vector<double>();
    s.w = new std::vector<double>();
    s.labels = new std::vector<std::string>();
    s.unlabelled = new std::vector<uint8_t>();
    s.has_labels = false;
    s.sx = new std::vector<std::string>();
    s.string_x = false;
    s.text_x = false;
    s.options = new std::string();
    s.used = new std::vector<uint8_t>();
    s.val = new std::vector<uint8_t>();
    s.off = new std::vector<double>();
    s.texts = new std::vector<std::string>();
    s.emb = new std::vector<double>();
    s.dims = new std::vector<size_t>();
    s.n_text = 0;
    s.has_side = false;
}

void FitDestroy(Vector &state_vector, AggregateInputData &, idx_t count) {
    auto states = FlatVector::GetData<FitState *>(state_vector);
    for (idx_t i = 0; i < count; i++) {
        auto &s = *states[i];
        delete s.kind;
        delete s.params;
        delete s.x;
        delete s.y;
        delete s.w;
        delete s.labels;
        delete s.unlabelled;
        delete s.sx;
        delete s.options;
        delete s.used;
        delete s.val;
        delete s.off;
        delete s.texts;
        delete s.emb;
        delete s.dims;
    }
}

// The memory guard of the fitting aggregates, read from the
// anofox_ml_max_fit_values setting at bind time.
// Settings of the fitting aggregates, read at bind time: the memory guard
// (anofox_ml_max_fit_values) and the thread budget of a fit
// (anofox_ml_threads, 0 = DuckDB's threads).
struct FitBindData : public FunctionData {
    FitBindData(uint64_t max_values_p, idx_t threads_p) : max_values(max_values_p), threads(threads_p) {
    }
    uint64_t max_values; // 0 = unlimited
    idx_t threads;
    unique_ptr<FunctionData> Copy() const override {
        return make_uniq<FitBindData>(max_values, threads);
    }
    bool Equals(const FunctionData &other) const override {
        auto &o = other.Cast<FitBindData>();
        return max_values == o.max_values && threads == o.threads;
    }
};

unique_ptr<FunctionData> FitBind(ClientContext &context, optional_ptr<AggregateFunctionInfo>) {
    Value v;
    uint64_t max_values = 100000000;
    if (context.TryGetCurrentSetting("anofox_ml_max_fit_values", v) && !v.IsNull()) {
        max_values = v.GetValue<uint64_t>();
    }
    idx_t threads = 0;
    if (context.TryGetCurrentSetting("anofox_ml_threads", v) && !v.IsNull()) {
        threads = v.GetValue<uint64_t>();
    }
    if (threads == 0) {
        threads = NumericCast<idx_t>(TaskScheduler::GetScheduler(context).NumberOfThreads());
    }
    return make_uniq<FitBindData>(max_values, threads);
}

idx_t FitThreads(const AggregateInputData &aggr) {
    return aggr.bind_data ? aggr.bind_data->Cast<FitBindData>().threads : 1;
}

void CheckFitSize(const AggregateInputData &aggr, idx_t n_values) {
    if (!aggr.bind_data) {
        return;
    }
    auto max_values = aggr.bind_data->Cast<FitBindData>().max_values;
    if (max_values > 0 && n_values > max_values) {
        throw InvalidInputException(
            "the training set of one group exceeds anofox_ml_max_fit_values (%llu rows x features); sample it "
            "(e.g. FROM t USING SAMPLE 1000000 ROWS) or raise the limit with SET anofox_ml_max_fit_values = ...",
            (unsigned long long)max_values);
    }
}

// Text (VARCHAR[]) and embedding (DOUBLE[][]) columns of
// ml_fit_with_features_agg and the matching ml_predict* overloads.
struct SideReader {
    UnifiedVectorFormat text_data, text_child, emb_data, emb_child, emb_values;

    SideReader(Vector &text, Vector &emb, idx_t count) {
        text.ToUnifiedFormat(count, text_data);
        compat::ListChild(text).ToUnifiedFormat(ListVector::GetListSize(text), text_child);
        emb.ToUnifiedFormat(count, emb_data);
        auto &lists = compat::ListChild(emb);
        auto n_lists = ListVector::GetListSize(emb);
        lists.ToUnifiedFormat(n_lists, emb_child);
        compat::ListChild(lists).ToUnifiedFormat(ListVector::GetListSize(lists), emb_values);
    }

    // Append row i's texts and embedding values and set its embedding widths;
    // false (nothing appended) when a list or an element is NULL.
    bool Read(idx_t i, std::vector<std::string> &texts, std::vector<double> &emb, std::vector<size_t> &dims) {
        auto ti = text_data.sel->get_index(i);
        auto ei = emb_data.sel->get_index(i);
        if (!text_data.validity.RowIsValid(ti) || !emb_data.validity.RowIsValid(ei)) {
            return false;
        }
        const auto &t = UnifiedVectorFormat::GetData<list_entry_t>(text_data)[ti];
        const auto &e = UnifiedVectorFormat::GetData<list_entry_t>(emb_data)[ei];
        if (HasNullElement(text_child, t) || HasNullElement(emb_child, e)) {
            return false;
        }
        auto inner = UnifiedVectorFormat::GetData<list_entry_t>(emb_child);
        for (idx_t j = 0; j < e.length; j++) {
            const auto &v = inner[emb_child.sel->get_index(e.offset + j)];
            if (v.length == 0 || HasNullElement(emb_values, v)) {
                return false;
            }
        }
        auto strs = UnifiedVectorFormat::GetData<string_t>(text_child);
        for (idx_t j = 0; j < t.length; j++) {
            texts.push_back(strs[text_child.sel->get_index(t.offset + j)].GetString());
        }
        auto values = UnifiedVectorFormat::GetData<double>(emb_values);
        dims.clear();
        for (idx_t j = 0; j < e.length; j++) {
            const auto &v = inner[emb_child.sel->get_index(e.offset + j)];
            dims.push_back(v.length);
            for (idx_t k = 0; k < v.length; k++) {
                emb.push_back(values[emb_values.sel->get_index(v.offset + k)]);
            }
        }
        return true;
    }

    idx_t TextLength(idx_t i) {
        auto ti = text_data.sel->get_index(i);
        return UnifiedVectorFormat::GetData<list_entry_t>(text_data)[ti].length;
    }
};

// Inputs: kind, [y,] x [, params [, weight]]; y is a string label when LABELS.
// With UNLABELLED, a NULL y of a semi-supervised kind is kept as an
// unlabelled row (y = -1, or a NULL label) instead of skipping the row.
// With HAS_VAL, a BOOLEAN validation flag follows x; with HAS_OFF, a DOUBLE
// offset (rows with a NULL flag or offset are skipped). With HAS_SIDE, a
// VARCHAR[] of texts and a DOUBLE[][] of embeddings follow x.
template <bool HAS_Y, bool HAS_W = false, bool LABELS = false, bool UNLABELLED = true, bool HAS_VAL = false,
          bool HAS_OFF = false, bool HAS_SIDE = false>
void FitUpdate(Vector inputs[], AggregateInputData &aggr, idx_t input_count, Vector &state_vector, idx_t count) {
    constexpr idx_t X = HAS_Y ? 2 : 1;
    constexpr idx_t P = X + 1 + (HAS_VAL || HAS_OFF ? 1 : 0) + (HAS_SIDE ? 2 : 0); // params, then weight
    UnifiedVectorFormat kind_data, y_data, x_data, val_data, params_data, w_data, sdata;
    inputs[0].ToUnifiedFormat(count, kind_data);
    if (HAS_Y) {
        inputs[1].ToUnifiedFormat(count, y_data);
    }
    inputs[X].ToUnifiedFormat(count, x_data);
    if (HAS_VAL || HAS_OFF) {
        inputs[X + 1].ToUnifiedFormat(count, val_data);
    }
    const bool has_params = input_count > P;
    if (has_params) {
        inputs[P].ToUnifiedFormat(count, params_data);
    }
    if (HAS_W) {
        inputs[P + 1].ToUnifiedFormat(count, w_data);
    }
    state_vector.ToUnifiedFormat(count, sdata);
    unique_ptr<SideReader> side;
    std::vector<size_t> dims;
    if (HAS_SIDE) {
        side = make_uniq<SideReader>(inputs[X + 1], inputs[X + 2], count);
    }

    auto kinds = UnifiedVectorFormat::GetData<string_t>(kind_data);
    auto lists = UnifiedVectorFormat::GetData<list_entry_t>(x_data);
    auto &child = compat::ListChild(inputs[X]);
    UnifiedVectorFormat child_data;
    child.ToUnifiedFormat(ListVector::GetListSize(inputs[X]), child_data);
    auto values = UnifiedVectorFormat::GetData<double>(child_data);
    auto states = UnifiedVectorFormat::GetData<FitState *>(sdata);

    for (idx_t i = 0; i < count; i++) {
        auto &s = *states[sdata.sel->get_index(i)];
        auto ki = kind_data.sel->get_index(i);
        auto yi = HAS_Y ? y_data.sel->get_index(i) : 0;
        auto xi = x_data.sel->get_index(i);
        auto wi = HAS_W ? w_data.sel->get_index(i) : 0;
        auto vi = HAS_VAL || HAS_OFF ? val_data.sel->get_index(i) : 0;
        const bool no_y = HAS_Y && !y_data.validity.RowIsValid(yi);
        const bool unlabelled = UNLABELLED && no_y && kind_data.validity.RowIsValid(ki) &&
                                anofox_ml_accepts_unlabelled(kinds[ki].GetString().c_str());
        if (!kind_data.validity.RowIsValid(ki) || (no_y && !unlabelled) || !x_data.validity.RowIsValid(xi) ||
            (HAS_W && !w_data.validity.RowIsValid(wi)) || ((HAS_VAL || HAS_OFF) && !val_data.validity.RowIsValid(vi))) {
            s.used->push_back(0); // rows with a NULL kind, target, feature list or weight are skipped
            continue;
        }
        const auto &entry = lists[xi];
        if (HasNullElement(child_data, entry)) {
            s.used->push_back(0);
            continue;
        }
        // Read the side inputs first: a NULL among them skips the row.
        const idx_t n_texts = s.texts->size();
        if (HAS_SIDE && !side->Read(i, *s.texts, *s.emb, dims)) {
            s.used->push_back(0);
            continue;
        }
        if (!s.initialized) {
            s.initialized = true;
            s.has_side = HAS_SIDE;
            if (HAS_SIDE) {
                s.n_text = side->TextLength(i);
                *s.dims = dims;
            }
            s.has_y = HAS_Y;
            s.has_w = HAS_W;
            s.has_labels = LABELS;
            *s.kind = kinds[ki].GetString();
            if (has_params) {
                auto pi = params_data.sel->get_index(i);
                if (params_data.validity.RowIsValid(pi)) {
                    *s.params = UnifiedVectorFormat::GetData<string_t>(params_data)[pi].GetString();
                }
            }
            s.n_cols = entry.length;
        }
        if (entry.length != s.n_cols) {
            throw InvalidInputException("ml_fit_agg: every feature list must have %llu values, got %llu",
                                        (unsigned long long)s.n_cols, (unsigned long long)entry.length);
        }
        if (HAS_SIDE && (s.texts->size() - n_texts != s.n_text || dims != *s.dims)) {
            throw InvalidInputException("ml_fit_with_features_agg: every row needs %llu texts and the same "
                                        "embedding widths as the first row",
                                        (unsigned long long)s.n_text);
        }
        for (idx_t j = 0; j < entry.length; j++) {
            s.x->push_back(values[child_data.sel->get_index(entry.offset + j)]);
        }
        if (HAS_Y && LABELS) {
            s.labels->push_back(unlabelled ? std::string()
                                           : UnifiedVectorFormat::GetData<string_t>(y_data)[yi].GetString());
            s.unlabelled->push_back(unlabelled ? 1 : 0);
        } else if (HAS_Y) {
            s.y->push_back(unlabelled ? -1.0 : UnifiedVectorFormat::GetData<double>(y_data)[yi]);
        }
        if (HAS_W) {
            s.w->push_back(UnifiedVectorFormat::GetData<double>(w_data)[wi]);
        }
        if (HAS_VAL) {
            s.val->push_back(UnifiedVectorFormat::GetData<bool>(val_data)[vi] ? 1 : 0);
        }
        if (HAS_OFF) {
            s.off->push_back(UnifiedVectorFormat::GetData<double>(val_data)[vi]);
        }
        s.n_rows++;
        s.used->push_back(1);
        CheckFitSize(aggr, s.x->size() + s.emb->size());
    }
}

// ml_fit_agg(kind VARCHAR, x VARCHAR[] [, params VARCHAR]) for the categorical
// encoders; rows with a NULL list or a NULL element are skipped.
void EncodeUpdate(Vector inputs[], AggregateInputData &aggr, idx_t input_count, Vector &state_vector, idx_t count) {
    UnifiedVectorFormat kind_data, x_data, params_data, sdata;
    inputs[0].ToUnifiedFormat(count, kind_data);
    inputs[1].ToUnifiedFormat(count, x_data);
    const bool has_params = input_count > 2;
    if (has_params) {
        inputs[2].ToUnifiedFormat(count, params_data);
    }
    state_vector.ToUnifiedFormat(count, sdata);
    auto kinds = UnifiedVectorFormat::GetData<string_t>(kind_data);
    auto lists = UnifiedVectorFormat::GetData<list_entry_t>(x_data);
    auto &child = compat::ListChild(inputs[1]);
    UnifiedVectorFormat child_data;
    child.ToUnifiedFormat(ListVector::GetListSize(inputs[1]), child_data);
    auto values = UnifiedVectorFormat::GetData<string_t>(child_data);
    auto states = UnifiedVectorFormat::GetData<FitState *>(sdata);
    for (idx_t i = 0; i < count; i++) {
        auto &s = *states[sdata.sel->get_index(i)];
        auto ki = kind_data.sel->get_index(i);
        auto xi = x_data.sel->get_index(i);
        if (!kind_data.validity.RowIsValid(ki) || !x_data.validity.RowIsValid(xi) ||
            HasNullElement(child_data, lists[xi])) {
            s.used->push_back(0);
            continue;
        }
        const auto &entry = lists[xi];
        if (!s.initialized) {
            s.initialized = true;
            s.string_x = true;
            *s.kind = kinds[ki].GetString();
            if (has_params) {
                auto pi = params_data.sel->get_index(i);
                if (params_data.validity.RowIsValid(pi)) {
                    *s.params = UnifiedVectorFormat::GetData<string_t>(params_data)[pi].GetString();
                }
            }
            s.n_cols = entry.length;
        }
        if (entry.length != s.n_cols) {
            throw InvalidInputException("ml_fit_agg: every feature list must have %llu values, got %llu",
                                        (unsigned long long)s.n_cols, (unsigned long long)entry.length);
        }
        for (idx_t j = 0; j < entry.length; j++) {
            s.sx->push_back(values[child_data.sel->get_index(entry.offset + j)].GetString());
        }
        s.n_rows++;
        s.used->push_back(1);
        CheckFitSize(aggr, s.sx->size());
    }
}

// ml_fit_agg(kind VARCHAR, text VARCHAR [, params VARCHAR]) for the text
// vectorizers: one document per row; rows with a NULL text are skipped.
void TextUpdate(Vector inputs[], AggregateInputData &aggr, idx_t input_count, Vector &state_vector, idx_t count) {
    UnifiedVectorFormat kind_data, text_data, params_data, sdata;
    inputs[0].ToUnifiedFormat(count, kind_data);
    inputs[1].ToUnifiedFormat(count, text_data);
    const bool has_params = input_count > 2;
    if (has_params) {
        inputs[2].ToUnifiedFormat(count, params_data);
    }
    state_vector.ToUnifiedFormat(count, sdata);
    auto kinds = UnifiedVectorFormat::GetData<string_t>(kind_data);
    auto texts = UnifiedVectorFormat::GetData<string_t>(text_data);
    auto states = UnifiedVectorFormat::GetData<FitState *>(sdata);
    for (idx_t i = 0; i < count; i++) {
        auto &s = *states[sdata.sel->get_index(i)];
        auto ki = kind_data.sel->get_index(i);
        auto ti = text_data.sel->get_index(i);
        if (!kind_data.validity.RowIsValid(ki) || !text_data.validity.RowIsValid(ti)) {
            s.used->push_back(0);
            continue;
        }
        if (!s.initialized) {
            s.initialized = true;
            s.text_x = true;
            *s.kind = kinds[ki].GetString();
            if (has_params) {
                auto pi = params_data.sel->get_index(i);
                if (params_data.validity.RowIsValid(pi)) {
                    *s.params = UnifiedVectorFormat::GetData<string_t>(params_data)[pi].GetString();
                }
            }
            s.n_cols = 1;
        }
        s.sx->push_back(texts[ti].GetString());
        s.n_rows++;
        s.used->push_back(1);
        CheckFitSize(aggr, s.sx->size());
    }
}

void FitCombine(Vector &source_vector, Vector &target_vector, AggregateInputData &aggr, idx_t count) {
    auto sources = FlatVector::GetData<FitState *>(source_vector);
    auto targets = FlatVector::GetData<FitState *>(target_vector);
    for (idx_t i = 0; i < count; i++) {
        auto &src = *sources[i];
        auto &tgt = *targets[i];
        tgt.used->insert(tgt.used->end(), src.used->begin(), src.used->end());
        if (!src.initialized) {
            continue;
        }
        if (!tgt.initialized) {
            tgt.initialized = true;
            tgt.has_y = src.has_y;
            tgt.has_w = src.has_w;
            tgt.has_labels = src.has_labels;
            tgt.string_x = src.string_x;
            tgt.text_x = src.text_x;
            tgt.has_side = src.has_side;
            tgt.n_text = src.n_text;
            *tgt.dims = *src.dims;
            *tgt.options = *src.options;
            *tgt.kind = *src.kind;
            *tgt.params = *src.params;
            tgt.n_cols = src.n_cols;
        } else if (tgt.n_cols != src.n_cols) {
            throw InvalidInputException("ml_fit_agg: feature lists of different lengths");
        } else if (tgt.has_side && (tgt.n_text != src.n_text || *tgt.dims != *src.dims)) {
            throw InvalidInputException("ml_fit_with_features_agg: text or embedding lists of different lengths");
        }
        tgt.texts->insert(tgt.texts->end(), src.texts->begin(), src.texts->end());
        tgt.emb->insert(tgt.emb->end(), src.emb->begin(), src.emb->end());
        tgt.x->insert(tgt.x->end(), src.x->begin(), src.x->end());
        tgt.y->insert(tgt.y->end(), src.y->begin(), src.y->end());
        tgt.w->insert(tgt.w->end(), src.w->begin(), src.w->end());
        tgt.labels->insert(tgt.labels->end(), src.labels->begin(), src.labels->end());
        tgt.unlabelled->insert(tgt.unlabelled->end(), src.unlabelled->begin(), src.unlabelled->end());
        tgt.val->insert(tgt.val->end(), src.val->begin(), src.val->end());
        tgt.off->insert(tgt.off->end(), src.off->begin(), src.off->end());
        tgt.sx->insert(tgt.sx->end(), src.sx->begin(), src.sx->end());
        tgt.n_rows += src.n_rows;
        CheckFitSize(aggr, tgt.x->size() + tgt.sx->size());
    }
}

void FitFinalize(Vector &state_vector, compat::FinalizeInput &aggr, Vector &result, idx_t count, idx_t offset) {
    auto states = FlatVector::GetData<FitState *>(state_vector);
    for (idx_t i = 0; i < count; i++) {
        auto &s = *states[i];
        idx_t row = i + offset;
        if (!s.initialized || s.n_rows == 0) {
            FlatVector::SetNull(result, row, true);
            continue;
        }
        CaptureUse("ml_fit_agg");
        AnofoxMlBytes blob {nullptr, 0};
        const double *w = s.has_w ? s.w->data() : nullptr;
        if (s.text_x) {
            std::vector<const char *> docs;
            docs.reserve(s.sx->size());
            for (const auto &v : *s.sx) {
                docs.push_back(v.c_str());
            }
            Check(anofox_ml_fit_text(s.kind->c_str(), s.params->c_str(), docs.data(), s.n_rows, FitThreads(aggr),
                                     &blob),
                  "ml_fit_agg");
        } else if (s.string_x) {
            std::vector<const char *> x;
            x.reserve(s.sx->size());
            for (const auto &v : *s.sx) {
                x.push_back(v.c_str());
            }
            Check(anofox_ml_fit_encoder(s.kind->c_str(), s.params->c_str(), x.data(), s.n_rows, s.n_cols, &blob),
                  "ml_fit_agg");
        } else if (s.has_labels) {
            std::vector<const char *> labels;
            labels.reserve(s.labels->size());
            for (idx_t j = 0; j < s.labels->size(); j++) {
                labels.push_back((*s.unlabelled)[j] ? nullptr : (*s.labels)[j].c_str());
            }
            Check(anofox_ml_fit_labels(s.kind->c_str(), s.params->c_str(), s.x->data(), s.n_rows, s.n_cols,
                                       labels.data(), w, FitThreads(aggr), &blob),
                  "ml_fit_agg");
        } else {
            Check(anofox_ml_fit(s.kind->c_str(), s.params->c_str(), s.x->data(), s.n_rows, s.n_cols,
                                s.has_y ? s.y->data() : nullptr, w, FitThreads(aggr), &blob),
                  "ml_fit_agg");
        }
        compat::FlatData<string_t>(result)[row] =
            StringVector::AddStringOrBlob(result, reinterpret_cast<const char *>(blob.data), blob.len);
        anofox_ml_free_bytes(blob);
    }
}

//===--------------------------------------------------------------------===//
// ml_fit_with_validation_agg(kind VARCHAR, y DOUBLE | VARCHAR, x DOUBLE[], is_validation BOOLEAN
//                            [, params VARCHAR [, weight DOUBLE]]) -> BLOB
// Rows with is_validation = true are the validation set of early stopping.
//===--------------------------------------------------------------------===//
void FitValidationFinalize(Vector &state_vector, compat::FinalizeInput &aggr, Vector &result, idx_t count,
                           idx_t offset) {
    auto states = FlatVector::GetData<FitState *>(state_vector);
    for (idx_t i = 0; i < count; i++) {
        auto &s = *states[i];
        idx_t row = i + offset;
        if (!s.initialized || s.n_rows == 0) {
            FlatVector::SetNull(result, row, true);
            continue;
        }
        CaptureUse("ml_fit_with_validation_agg");
        AnofoxMlBytes blob {nullptr, 0};
        std::vector<const char *> labels;
        for (const auto &l : *s.labels) {
            labels.push_back(l.c_str());
        }
        Check(anofox_ml_fit_validation(s.kind->c_str(), s.params->c_str(), s.x->data(), s.n_rows, s.n_cols,
                                       s.has_labels ? nullptr : s.y->data(), s.has_labels ? labels.data() : nullptr,
                                       s.has_w ? s.w->data() : nullptr, s.val->data(), FitThreads(aggr), &blob),
              "ml_fit_with_validation_agg");
        compat::FlatData<string_t>(result)[row] =
            StringVector::AddStringOrBlob(result, reinterpret_cast<const char *>(blob.data), blob.len);
        anofox_ml_free_bytes(blob);
    }
}

//===--------------------------------------------------------------------===//
// ml_fit_with_offset_agg(kind VARCHAR, y DOUBLE, x DOUBLE[], offset DOUBLE [, params VARCHAR [, weight DOUBLE]])
//   -> BLOB
// GLM fit with an offset on the link scale (e.g. ln(exposure)).
//===--------------------------------------------------------------------===//
void FitOffsetFinalize(Vector &state_vector, compat::FinalizeInput &aggr, Vector &result, idx_t count,
                       idx_t offset) {
    auto states = FlatVector::GetData<FitState *>(state_vector);
    for (idx_t i = 0; i < count; i++) {
        auto &s = *states[i];
        idx_t row = i + offset;
        if (!s.initialized || s.n_rows == 0) {
            FlatVector::SetNull(result, row, true);
            continue;
        }
        CaptureUse("ml_fit_with_offset_agg");
        AnofoxMlBytes blob {nullptr, 0};
        Check(anofox_ml_fit_offset(s.kind->c_str(), s.params->c_str(), s.x->data(), s.n_rows, s.n_cols, s.y->data(),
                                   s.has_w ? s.w->data() : nullptr, s.off->data(), FitThreads(aggr), &blob),
              "ml_fit_with_offset_agg");
        compat::FlatData<string_t>(result)[row] =
            StringVector::AddStringOrBlob(result, reinterpret_cast<const char *>(blob.data), blob.len);
        anofox_ml_free_bytes(blob);
    }
}

//===--------------------------------------------------------------------===//
// ml_fit_with_group_agg(kind VARCHAR, y DOUBLE, x DOUBLE[], query DOUBLE [, params VARCHAR [, weight DOUBLE]])
//   -> BLOB
// Learning to rank (fit_with_group): one query id per row, collected like an
// offset; the Rust side orders the rows by query.
//===--------------------------------------------------------------------===//
void FitGroupFinalize(Vector &state_vector, compat::FinalizeInput &aggr, Vector &result, idx_t count,
                      idx_t offset) {
    auto states = FlatVector::GetData<FitState *>(state_vector);
    for (idx_t i = 0; i < count; i++) {
        auto &s = *states[i];
        idx_t row = i + offset;
        if (!s.initialized || s.n_rows == 0) {
            FlatVector::SetNull(result, row, true);
            continue;
        }
        CaptureUse("ml_fit_with_group_agg");
        AnofoxMlBytes blob {nullptr, 0};
        Check(anofox_ml_fit_group(s.kind->c_str(), s.params->c_str(), s.x->data(), s.n_rows, s.n_cols, s.y->data(),
                                  s.has_w ? s.w->data() : nullptr, s.off->data(), FitThreads(aggr), &blob),
              "ml_fit_with_group_agg");
        compat::FlatData<string_t>(result)[row] =
            StringVector::AddStringOrBlob(result, reinterpret_cast<const char *>(blob.data), blob.len);
        anofox_ml_free_bytes(blob);
    }
}

//===--------------------------------------------------------------------===//
// ml_fit_with_features_agg(kind VARCHAR, y DOUBLE | VARCHAR, x DOUBLE[], text VARCHAR[],
//                          embeddings DOUBLE[][] [, params VARCHAR [, weight DOUBLE]]) -> BLOB
// CatBoost's text and embedding features besides x; either list may be empty.
//===--------------------------------------------------------------------===//
void FitFeaturesFinalize(Vector &state_vector, compat::FinalizeInput &aggr, Vector &result, idx_t count,
                         idx_t offset) {
    auto states = FlatVector::GetData<FitState *>(state_vector);
    for (idx_t i = 0; i < count; i++) {
        auto &s = *states[i];
        idx_t row = i + offset;
        if (!s.initialized || s.n_rows == 0) {
            FlatVector::SetNull(result, row, true);
            continue;
        }
        CaptureUse("ml_fit_with_features_agg");
        std::vector<const char *> texts, labels;
        texts.reserve(s.texts->size());
        for (const auto &t : *s.texts) {
            texts.push_back(t.c_str());
        }
        if (s.has_labels) {
            labels.reserve(s.labels->size());
            for (const auto &l : *s.labels) {
                labels.push_back(l.c_str());
            }
        }
        AnofoxMlBytes blob {nullptr, 0};
        Check(anofox_ml_fit_features(s.kind->c_str(), s.params->c_str(), s.x->data(), s.n_rows, s.n_cols,
                                     s.has_labels ? nullptr : s.y->data(), s.has_labels ? labels.data() : nullptr,
                                     s.has_w ? s.w->data() : nullptr, texts.data(), s.n_text, s.emb->data(),
                                     s.dims->data(), s.dims->size(), FitThreads(aggr), &blob),
              "ml_fit_with_features_agg");
        compat::FlatData<string_t>(result)[row] =
            StringVector::AddStringOrBlob(result, reinterpret_cast<const char *>(blob.data), blob.len);
        anofox_ml_free_bytes(blob);
    }
}

//===--------------------------------------------------------------------===//
// ml_tune_agg(kind VARCHAR, y DOUBLE | VARCHAR, x DOUBLE[], search_space VARCHAR [, options VARCHAR])
//   -> STRUCT(best_params VARCHAR, best_score DOUBLE, model BLOB, trials VARCHAR)
// Grid / random search with k-fold CV; the search space rides in `params`.
//===--------------------------------------------------------------------===//
template <bool LABELS>
void TuneUpdate(Vector inputs[], AggregateInputData &aggr, idx_t input_count, Vector &state_vector, idx_t count) {
    FitUpdate<true, false, LABELS, false>(inputs, aggr, 4, state_vector, count);
    if (input_count < 5) {
        return;
    }
    UnifiedVectorFormat options_data, sdata;
    inputs[4].ToUnifiedFormat(count, options_data);
    state_vector.ToUnifiedFormat(count, sdata);
    auto states = UnifiedVectorFormat::GetData<FitState *>(sdata);
    for (idx_t i = 0; i < count; i++) {
        auto &s = *states[sdata.sel->get_index(i)];
        auto oi = options_data.sel->get_index(i);
        if (s.options->empty() && options_data.validity.RowIsValid(oi)) {
            *s.options = UnifiedVectorFormat::GetData<string_t>(options_data)[oi].GetString();
        }
    }
}

LogicalType TuneType() {
    child_list_t<LogicalType> fields;
    fields.emplace_back("best_params", LogicalType(LogicalTypeId::VARCHAR));
    fields.emplace_back("best_score", LogicalType(LogicalTypeId::DOUBLE));
    fields.emplace_back("model", LogicalType(LogicalTypeId::BLOB));
    fields.emplace_back("trials", LogicalType(LogicalTypeId::VARCHAR));
    return LogicalType::STRUCT(std::move(fields));
}

void TuneFinalize(Vector &state_vector, compat::FinalizeInput &aggr, Vector &result, idx_t count, idx_t offset) {
    auto states = FlatVector::GetData<FitState *>(state_vector);
    auto &best_params = compat::StructField(result, 0);
    auto &model = compat::StructField(result, 2);
    auto &trials = compat::StructField(result, 3);
    for (idx_t i = 0; i < count; i++) {
        auto &s = *states[i];
        idx_t row = i + offset;
        if (!s.initialized || s.n_rows == 0) {
            FlatVector::SetNull(result, row, true);
            continue;
        }
        CaptureUse("ml_tune_agg");
        std::vector<const char *> labels;
        for (const auto &l : *s.labels) {
            labels.push_back(l.c_str());
        }
        AnofoxMlTuneResult r {};
        Check(anofox_ml_tune(s.kind->c_str(), s.params->c_str(), s.options->c_str(), s.x->data(), s.n_rows,
                             s.n_cols, s.has_labels ? nullptr : s.y->data(), s.has_labels ? labels.data() : nullptr,
                             FitThreads(aggr), &r),
              "ml_tune_agg");
        compat::FlatData<string_t>(best_params)[row] = StringVector::AddString(best_params, r.best_params);
        compat::FlatData<double>(compat::StructField(result, 1))[row] = r.best_score;
        compat::FlatData<string_t>(model)[row] =
            StringVector::AddStringOrBlob(model, reinterpret_cast<const char *>(r.model.data), r.model.len);
        compat::FlatData<string_t>(trials)[row] = StringVector::AddString(trials, r.trials);
        anofox_ml_free_tune_result(r);
    }
}

//===--------------------------------------------------------------------===//
// ml_rfe_agg(kind VARCHAR, y DOUBLE | VARCHAR, x DOUBLE[] [, params VARCHAR [, options VARCHAR]])
//   -> STRUCT(support BOOLEAN[], ranking INTEGER[], model BLOB)
// Recursive feature elimination; model is fitted on the selected features.
//===--------------------------------------------------------------------===//
template <bool LABELS>
void RfeUpdate(Vector inputs[], AggregateInputData &aggr, idx_t input_count, Vector &state_vector, idx_t count) {
    if (input_count >= 5) {
        TuneUpdate<LABELS>(inputs, aggr, input_count, state_vector, count);
    } else {
        FitUpdate<true, false, LABELS, false>(inputs, aggr, input_count, state_vector, count);
    }
}

LogicalType RfeType() {
    child_list_t<LogicalType> fields;
    fields.emplace_back("support", LogicalType::LIST(LogicalType(LogicalTypeId::BOOLEAN)));
    fields.emplace_back("ranking", LogicalType::LIST(LogicalType(LogicalTypeId::INTEGER)));
    fields.emplace_back("model", LogicalType(LogicalTypeId::BLOB));
    return LogicalType::STRUCT(std::move(fields));
}

void RfeFinalize(Vector &state_vector, compat::FinalizeInput &aggr, Vector &result, idx_t count, idx_t offset) {
    auto states = FlatVector::GetData<FitState *>(state_vector);
    for (idx_t i = 0; i < count; i++) {
        auto &s = *states[i];
        idx_t row = i + offset;
        if (!s.initialized || s.n_rows == 0) {
            FlatVector::SetNull(result, row, true);
            continue;
        }
        CaptureUse("ml_rfe_agg");
        std::vector<const char *> labels;
        for (const auto &l : *s.labels) {
            labels.push_back(l.c_str());
        }
        AnofoxMlRfeResult r {};
        Check(anofox_ml_rfe(s.kind->c_str(), s.params->c_str(), s.options->c_str(), s.x->data(), s.n_rows, s.n_cols,
                            s.has_labels ? nullptr : s.y->data(), s.has_labels ? labels.data() : nullptr,
                            FitThreads(aggr), &r),
              "ml_rfe_agg");
        vector<Value> support, ranking;
        for (size_t j = 0; j < r.support.len; j++) {
            support.push_back(Value::BOOLEAN(r.support.data[j] != 0));
            ranking.push_back(Value::INTEGER(static_cast<int32_t>(r.ranking.data[j])));
        }
        child_list_t<Value> fields;
        fields.emplace_back("support", Value::LIST(LogicalType(LogicalTypeId::BOOLEAN), std::move(support)));
        fields.emplace_back("ranking", Value::LIST(LogicalType(LogicalTypeId::INTEGER), std::move(ranking)));
        fields.emplace_back("model", Value::BLOB(reinterpret_cast<const_data_ptr_t>(r.model.data), r.model.len));
        anofox_ml_free_rfe_result(r);
        result.SetValue(row, Value::STRUCT(std::move(fields)));
    }
}

//===--------------------------------------------------------------------===//
// ml_learning_curve_agg / ml_validation_curve_agg / ml_permutation_test_agg /
// ml_nested_cv_agg / ml_bootstrap_validate_agg
//   (kind VARCHAR, y DOUBLE | VARCHAR, x DOUBLE[] [, params VARCHAR [, options VARCHAR]])
// Model selection by cross-validation or the bootstrap; the grid methods
// take options.param_grid.
//===--------------------------------------------------------------------===//
LogicalType SelectType(const std::string &method) {
    const auto D = LogicalType(LogicalTypeId::DOUBLE), V = LogicalType(LogicalTypeId::VARCHAR);
    const auto BI = LogicalType(LogicalTypeId::BIGINT);
    auto curve = [&](child_list_t<LogicalType> f) {
        for (auto name : {"train_score", "train_score_std", "test_score", "test_score_std"}) {
            f.emplace_back(name, D);
        }
        return LogicalType::LIST(LogicalType::STRUCT(std::move(f)));
    };
    if (method == "learning_curve") {
        return curve({{"train_size", BI}});
    }
    if (method == "validation_curve") {
        return curve({{"params", V}});
    }
    if (method == "permutation_test") {
        return LogicalType::STRUCT({{"score", D}, {"p_value", D}, {"permutation_scores", LogicalType::LIST(D)}});
    }
    if (method == "nested_cv") {
        auto fold = LogicalType::STRUCT({{"fold", BI}, {"score", D}, {"inner_score", D}, {"params", V}});
        return LogicalType::STRUCT({{"score", D}, {"score_std", D}, {"folds", LogicalType::LIST(fold)}});
    }
    child_list_t<LogicalType> f;
    for (auto name : {"apparent", "out_of_bag", "point632", "point632_plus", "optimism_corrected", "no_information",
                      "relative_overfitting"}) {
        f.emplace_back(name, D);
    }
    f.emplace_back("n_skipped", BI);
    return LogicalType::STRUCT(std::move(f));
}

template <const char *METHOD>
void SelectFinalize(Vector &state_vector, compat::FinalizeInput &aggr, Vector &result, idx_t count, idx_t offset) {
    const std::string method = METHOD;
    const std::string function = "ml_" + method + "_agg";
    auto states = FlatVector::GetData<FitState *>(state_vector);
    for (idx_t i = 0; i < count; i++) {
        auto &s = *states[i];
        idx_t row = i + offset;
        if (!s.initialized || s.n_rows == 0) {
            FlatVector::SetNull(result, row, true);
            continue;
        }
        CaptureUse(function.c_str());
        std::vector<const char *> labels;
        for (const auto &l : *s.labels) {
            labels.push_back(l.c_str());
        }
        AnofoxMlStrings texts {nullptr, 0};
        AnofoxMlDoubles values {nullptr, 0};
        size_t cols = 0;
        Check(anofox_ml_select(METHOD, s.kind->c_str(), s.params->c_str(), s.options->c_str(), s.x->data(), s.n_rows,
                               s.n_cols, s.has_labels ? nullptr : s.y->data(),
                               s.has_labels ? labels.data() : nullptr, FitThreads(aggr), &texts, &values, &cols),
              function.c_str());
        const idx_t n = cols ? values.len / cols : 0;
        auto v = [&](idx_t r, idx_t c) { return values.data[r * cols + c]; };
        auto type = SelectType(method);
        Value out;
        if (method == "learning_curve" || method == "validation_curve") {
            auto &fields = StructType::GetChildTypes(ListType::GetChildType(type));
            vector<Value> rows;
            for (idx_t r = 0; r < n; r++) {
                child_list_t<Value> f;
                idx_t c = 0;
                if (method == "learning_curve") {
                    f.emplace_back(fields[0].first, Value::BIGINT(static_cast<int64_t>(v(r, c++))));
                } else {
                    f.emplace_back(fields[0].first, Value(texts.data[r]));
                }
                for (; c < cols; c++) {
                    f.emplace_back(fields[f.size()].first, Value::DOUBLE(v(r, c)));
                }
                rows.push_back(Value::STRUCT(std::move(f)));
            }
            out = Value::LIST(ListType::GetChildType(type), std::move(rows));
        } else if (method == "permutation_test") {
            vector<Value> perms;
            for (idx_t c = 2; c < cols; c++) {
                perms.push_back(Value::DOUBLE(v(0, c)));
            }
            out = Value::STRUCT({{"score", Value::DOUBLE(v(0, 0))},
                                 {"p_value", Value::DOUBLE(v(0, 1))},
                                 {"permutation_scores", Value::LIST(LogicalType(LogicalTypeId::DOUBLE), perms)}});
        } else if (method == "nested_cv") {
            vector<Value> folds;
            double sum = 0, sq = 0;
            for (idx_t r = 0; r < n; r++) {
                sum += v(r, 0);
                folds.push_back(Value::STRUCT({{"fold", Value::BIGINT(static_cast<int64_t>(r))},
                                               {"score", Value::DOUBLE(v(r, 0))},
                                               {"inner_score", Value::DOUBLE(v(r, 1))},
                                               {"params", Value(texts.data[r])}}));
            }
            const double mean = n ? sum / n : 0;
            for (idx_t r = 0; r < n; r++) {
                sq += (v(r, 0) - mean) * (v(r, 0) - mean);
            }
            out = Value::STRUCT({{"score", Value::DOUBLE(mean)},
                                 {"score_std", Value::DOUBLE(n ? std::sqrt(sq / n) : 0)},
                                 {"folds", Value::LIST(ListType::GetChildType(StructType::GetChildType(type, 2)),
                                                       std::move(folds))}});
        } else {
            child_list_t<Value> f;
            auto &fields = StructType::GetChildTypes(type);
            for (idx_t c = 0; c + 1 < cols; c++) {
                f.emplace_back(fields[c].first, Value::DOUBLE(v(0, c)));
            }
            f.emplace_back("n_skipped", Value::BIGINT(static_cast<int64_t>(v(0, cols - 1))));
            out = Value::STRUCT(std::move(f));
        }
        anofox_ml_free_strings(texts);
        anofox_ml_free_doubles(values);
        result.SetValue(row, out);
    }
}

const char kLearningCurve[] = "learning_curve";
const char kValidationCurve[] = "validation_curve";
const char kPermutationTest[] = "permutation_test";
const char kNestedCv[] = "nested_cv";
const char kBootstrapValidate[] = "bootstrap_validate";

//===--------------------------------------------------------------------===//
// ml_cluster_agg(kind VARCHAR, x DOUBLE[] [, params VARCHAR [, weight DOUBLE]]) -> BIGINT[]
// ml_outlier_score_agg(kind VARCHAR, x DOUBLE[] [, params VARCHAR [, weight DOUBLE]]) -> DOUBLE[]
// Fit on the group and return one value per input row, in input order (use
// ORDER BY inside the aggregate to fix it); skipped rows get NULL.
//===--------------------------------------------------------------------===//
template <const char *FUNCTION, const char *METHODS, class T>
void RowsFinalize(Vector &state_vector, compat::FinalizeInput &aggr, Vector &result, idx_t count, idx_t offset) {
    auto states = FlatVector::GetData<FitState *>(state_vector);
    auto entries = compat::FlatData<list_entry_t>(result);
    for (idx_t i = 0; i < count; i++) {
        auto &s = *states[i];
        idx_t row = i + offset;
        if (!s.initialized || s.n_rows == 0) {
            FlatVector::SetNull(result, row, true);
            continue;
        }
        CaptureUse(FUNCTION);
        AnofoxMlDoubles out {nullptr, 0};
        size_t out_cols = 0;
        Check(anofox_ml_fit_apply(s.kind->c_str(), s.params->c_str(), s.x->data(), s.n_rows, s.n_cols,
                                  s.has_y ? s.y->data() : nullptr, s.has_w ? s.w->data() : nullptr, METHODS,
                                  FitThreads(aggr), &out, &out_cols),
              FUNCTION);
        if (out_cols != 1) {
            anofox_ml_free_doubles(out);
            throw InvalidInputException("%s: %s returns %llu values per row", FUNCTION, s.kind->c_str(),
                                        (unsigned long long)out_cols);
        }
        idx_t list_offset = ListVector::GetListSize(result);
        idx_t n = s.used->size();
        ListVector::Reserve(result, list_offset + n);
        auto &child = compat::ListChild(result);
        auto child_data = compat::FlatData<T>(child);
        auto &child_validity = compat::FlatValidity(child);
        idx_t next = 0;
        for (idx_t r = 0; r < n; r++) {
            if ((*s.used)[r]) {
                child_data[list_offset + r] = static_cast<T>(out.data[next++]);
            } else {
                child_validity.SetInvalid(list_offset + r);
            }
        }
        anofox_ml_free_doubles(out);
        ListVector::SetListSize(result, list_offset + n);
        entries[row] = list_entry_t(list_offset, n);
    }
}

//===--------------------------------------------------------------------===//
// ml_fit_transform_agg(kind VARCHAR, [y DOUBLE,] x DOUBLE[] [, params VARCHAR]) -> DOUBLE[][]
// The output of a fit on the group for each input row: the stored training
// embedding (t-SNE, Isomap, LLE, MDS; TargetEncoder's cross-fitted encoding)
// or else `transform` of the training rows. Row order as in RowsFinalize.
//===--------------------------------------------------------------------===//
void FitTransformFinalize(Vector &state_vector, compat::FinalizeInput &aggr, Vector &result, idx_t count,
                          idx_t offset) {
    static constexpr const char *FUNCTION = "ml_fit_transform_agg";
    auto states = FlatVector::GetData<FitState *>(state_vector);
    auto entries = compat::FlatData<list_entry_t>(result);
    for (idx_t i = 0; i < count; i++) {
        auto &s = *states[i];
        idx_t row = i + offset;
        if (!s.initialized || s.n_rows == 0) {
            FlatVector::SetNull(result, row, true);
            continue;
        }
        CaptureUse(FUNCTION);
        AnofoxMlDoubles out {nullptr, 0};
        size_t out_cols = 0;
        Check(anofox_ml_fit_apply(s.kind->c_str(), s.params->c_str(), s.x->data(), s.n_rows, s.n_cols,
                                  s.has_y ? s.y->data() : nullptr, s.has_w ? s.w->data() : nullptr,
                                  "embedding,transform", FitThreads(aggr), &out, &out_cols),
              FUNCTION);
        // Outer list: one entry per input row; inner list: out_cols values.
        idx_t n = s.used->size();
        idx_t outer_offset = ListVector::GetListSize(result);
        ListVector::Reserve(result, outer_offset + n);
        auto &rows = compat::ListChild(result);
        auto row_entries = compat::FlatData<list_entry_t>(rows);
        auto &row_validity = compat::FlatValidity(rows);
        idx_t value_offset = ListVector::GetListSize(rows);
        ListVector::Reserve(rows, value_offset + s.n_rows * out_cols);
        auto values = compat::FlatData<double>(compat::ListChild(rows));
        idx_t next = 0;
        for (idx_t r = 0; r < n; r++) {
            if ((*s.used)[r]) {
                memcpy(values + value_offset, out.data + next * out_cols, out_cols * sizeof(double));
                row_entries[outer_offset + r] = list_entry_t(value_offset, out_cols);
                value_offset += out_cols;
                next++;
            } else {
                row_validity.SetInvalid(outer_offset + r);
            }
        }
        anofox_ml_free_doubles(out);
        ListVector::SetListSize(rows, value_offset);
        ListVector::SetListSize(result, outer_offset + n);
        entries[row] = list_entry_t(outer_offset, n);
    }
}

constexpr char kClusterAgg[] = "ml_cluster_agg";
constexpr char kClusterMethods[] = "labels,predict";
constexpr char kOutlierAgg[] = "ml_outlier_score_agg";
constexpr char kOutlierMethods[] = "score_samples,decision_function";

//===--------------------------------------------------------------------===//
// Row-wise model application. Consecutive rows with the same model BLOB are
// sent to the FFI in one call; `emit(row, values, n_values)` writes one
// output row.
//===--------------------------------------------------------------------===//
// `call(model, x, rows, n_cols)` runs the FFI on one batch of rows.
template <class CALL>
void ApplyBatchedWith(DataChunk &args, const char *function, Vector &result, CALL &&call) {
    idx_t count = args.size();
    UnifiedVectorFormat model_data, x_data;
    args.data[0].ToUnifiedFormat(count, model_data);
    args.data[1].ToUnifiedFormat(count, x_data);
    auto models = UnifiedVectorFormat::GetData<string_t>(model_data);
    auto lists = UnifiedVectorFormat::GetData<list_entry_t>(x_data);
    auto &child = compat::ListChild(args.data[1]);
    UnifiedVectorFormat child_data;
    child.ToUnifiedFormat(ListVector::GetListSize(args.data[1]), child_data);
    auto values = UnifiedVectorFormat::GetData<double>(child_data);

    result.SetVectorType(VectorType::FLAT_VECTOR);
    auto &validity = compat::FlatValidity(result);
    CaptureUse(function);

    std::vector<idx_t> rows;
    std::vector<double> x;
    string_t current;
    idx_t n_cols = 0;
    auto flush = [&]() {
        if (rows.empty()) {
            return;
        }
        call(current, x, rows, n_cols);
        rows.clear();
        x.clear();
    };

    for (idx_t i = 0; i < count; i++) {
        auto mi = model_data.sel->get_index(i);
        auto xi = x_data.sel->get_index(i);
        if (!model_data.validity.RowIsValid(mi) || !x_data.validity.RowIsValid(xi)) {
            validity.SetInvalid(i);
            continue;
        }
        const auto &model = models[mi];
        const auto &entry = lists[xi];
        if (HasNullElement(child_data, entry)) {
            validity.SetInvalid(i);
            continue;
        }
        bool same = !rows.empty() && model.GetSize() == current.GetSize() &&
                    (model.GetData() == current.GetData() ||
                     memcmp(model.GetData(), current.GetData(), model.GetSize()) == 0);
        if (!same || entry.length != n_cols) {
            flush();
            current = model;
            n_cols = entry.length;
        }
        for (idx_t j = 0; j < entry.length; j++) {
            x.push_back(values[child_data.sel->get_index(entry.offset + j)]);
        }
        rows.push_back(i);
    }
    flush();
}

template <class EMIT>
void ApplyBatched(DataChunk &args, const char *function, const char *method, Vector &result, EMIT &&emit) {
    ApplyBatchedWith(args, function, result,
                     [&](string_t model, std::vector<double> &x, std::vector<idx_t> &rows, idx_t n_cols) {
                         AnofoxMlDoubles out {nullptr, 0};
                         size_t out_cols = 0;
                         Check(anofox_ml_apply(reinterpret_cast<const uint8_t *>(model.GetData()), model.GetSize(),
                                               method, x.data(), rows.size(), n_cols, &out, &out_cols),
                               function);
                         for (idx_t r = 0; r < rows.size(); r++) {
                             emit(rows[r], out.data + r * out_cols, out_cols);
                         }
                         anofox_ml_free_doubles(out);
                     });
}

//===--------------------------------------------------------------------===//
// ml_predict_label(model BLOB, x DOUBLE[]) -> VARCHAR (string class label)
//===--------------------------------------------------------------------===//
void MlPredictLabelFunction(DataChunk &args, ExpressionState &state, Vector &result) {
    auto out = compat::FlatData<string_t>(result);
    ApplyBatchedWith(args, "ml_predict_label", result,
                     [&](string_t model, std::vector<double> &x, std::vector<idx_t> &rows, idx_t n_cols) {
                         AnofoxMlStrings labels {nullptr, 0};
                         Check(anofox_ml_predict_labels(reinterpret_cast<const uint8_t *>(model.GetData()),
                                                        model.GetSize(), x.data(), rows.size(), n_cols, &labels),
                               "ml_predict_label");
                         for (idx_t r = 0; r < rows.size(); r++) {
                             out[rows[r]] = StringVector::AddString(result, labels.data[r]);
                         }
                         anofox_ml_free_strings(labels);
                     });
}

//===--------------------------------------------------------------------===//
// ml_predict_interval(model BLOB, x DOUBLE[], alpha DOUBLE) -> STRUCT(lower, upper)
// ml_predict_set(model BLOB, x DOUBLE[], alpha DOUBLE) -> VARCHAR[]
// Conformal predictions of a model calibrated with ml_conformalize_agg.
//===--------------------------------------------------------------------===//

// Run `call(rows, alpha)` on the rows of one model batch, split into runs of
// equal alpha; rows with a NULL alpha become NULL.
template <class CALL>
void ByAlpha(DataChunk &args, Vector &result, std::vector<idx_t> &rows, std::vector<double> &x, idx_t n_cols,
             CALL &&call) {
    UnifiedVectorFormat alpha_data;
    args.data[2].ToUnifiedFormat(args.size(), alpha_data);
    auto alphas = UnifiedVectorFormat::GetData<double>(alpha_data);
    std::vector<idx_t> run_rows;
    std::vector<double> run_x;
    double run_alpha = 0;
    auto flush = [&]() {
        if (!run_rows.empty()) {
            call(run_rows, run_x, run_alpha);
        }
        run_rows.clear();
        run_x.clear();
    };
    for (idx_t r = 0; r < rows.size(); r++) {
        auto ai = alpha_data.sel->get_index(rows[r]);
        if (!alpha_data.validity.RowIsValid(ai)) {
            FlatVector::SetNull(result, rows[r], true);
            continue;
        }
        if (!run_rows.empty() && alphas[ai] != run_alpha) {
            flush();
        }
        run_alpha = alphas[ai];
        run_rows.push_back(rows[r]);
        run_x.insert(run_x.end(), x.begin() + r * n_cols, x.begin() + (r + 1) * n_cols);
    }
    flush();
}

LogicalType IntervalType() {
    child_list_t<LogicalType> fields;
    fields.emplace_back("lower", LogicalType(LogicalTypeId::DOUBLE));
    fields.emplace_back("upper", LogicalType(LogicalTypeId::DOUBLE));
    return LogicalType::STRUCT(std::move(fields));
}

void MlPredictIntervalFunction(DataChunk &args, ExpressionState &state, Vector &result) {
    auto lower = compat::FlatData<double>(compat::StructField(result, 0));
    auto upper = compat::FlatData<double>(compat::StructField(result, 1));
    ApplyBatchedWith(
        args, "ml_predict_interval", result,
        [&](string_t model, std::vector<double> &x, std::vector<idx_t> &rows, idx_t n_cols) {
            ByAlpha(args, result, rows, x, n_cols, [&](std::vector<idx_t> &run, std::vector<double> &rx, double alpha) {
                AnofoxMlDoubles out {nullptr, 0};
                Check(anofox_ml_predict_interval(reinterpret_cast<const uint8_t *>(model.GetData()), model.GetSize(),
                                                 rx.data(), run.size(), n_cols, alpha, &out),
                      "ml_predict_interval");
                for (idx_t r = 0; r < run.size(); r++) {
                    lower[run[r]] = out.data[2 * r];
                    upper[run[r]] = out.data[2 * r + 1];
                }
                anofox_ml_free_doubles(out);
            });
        });
}

//===--------------------------------------------------------------------===//
// ml_kneighbors(model BLOB, x DOUBLE[] [, k]) -> STRUCT(indices BIGINT[], distances DOUBLE[])
// The k nearest training rows (0-based positions in the fit's input order).
//===--------------------------------------------------------------------===//
LogicalType NeighborsType() {
    child_list_t<LogicalType> fields;
    fields.emplace_back("indices", LogicalType::LIST(LogicalType(LogicalTypeId::BIGINT)));
    fields.emplace_back("distances", LogicalType::LIST(LogicalType(LogicalTypeId::DOUBLE)));
    return LogicalType::STRUCT(std::move(fields));
}

void MlKneighborsFunction(DataChunk &args, ExpressionState &state, Vector &result) {
    std::vector<std::pair<idx_t, Value>> rows_out;
    auto search = [&](string_t model, std::vector<idx_t> &run, std::vector<double> &rx, idx_t n_cols, double k) {
        if (k < 0 || k != std::floor(k)) {
            throw InvalidInputException("ml_kneighbors: k must be a non-negative integer, got %g", k);
        }
        AnofoxMlDoubles dist {nullptr, 0}, idx {nullptr, 0};
        size_t kk = 0;
        Check(anofox_ml_kneighbors(reinterpret_cast<const uint8_t *>(model.GetData()), model.GetSize(), rx.data(),
                                   run.size(), n_cols, static_cast<size_t>(k), &dist, &idx, &kk),
              "ml_kneighbors");
        for (idx_t r = 0; r < run.size(); r++) {
            vector<Value> indices, distances;
            for (size_t j = 0; j < kk; j++) {
                indices.push_back(Value::BIGINT(static_cast<int64_t>(idx.data[r * kk + j])));
                distances.push_back(Value::DOUBLE(dist.data[r * kk + j]));
            }
            child_list_t<Value> fields;
            fields.emplace_back("indices", Value::LIST(LogicalType(LogicalTypeId::BIGINT), std::move(indices)));
            fields.emplace_back("distances", Value::LIST(LogicalType(LogicalTypeId::DOUBLE), std::move(distances)));
            rows_out.emplace_back(run[r], Value::STRUCT(std::move(fields)));
        }
        anofox_ml_free_doubles(dist);
        anofox_ml_free_doubles(idx);
    };
    ApplyBatchedWith(args, "ml_kneighbors", result,
                     [&](string_t model, std::vector<double> &x, std::vector<idx_t> &rows, idx_t n_cols) {
                         if (args.ColumnCount() < 3) {
                             search(model, rows, x, n_cols, 0);
                             return;
                         }
                         ByAlpha(args, result, rows, x, n_cols,
                                 [&](std::vector<idx_t> &run, std::vector<double> &rx, double k) {
                                     search(model, run, rx, n_cols, k);
                                 });
                     });
    for (auto &row : rows_out) {
        result.SetValue(row.first, row.second);
    }
}

// ml_radius_neighbors(model BLOB, x DOUBLE[] [, radius DOUBLE]) -> STRUCT(indices, distances):
// the training rows within the radius (default: the model's fitted radius).
void MlRadiusNeighborsFunction(DataChunk &args, ExpressionState &state, Vector &result) {
    std::vector<std::pair<idx_t, Value>> rows_out;
    auto search = [&](string_t model, std::vector<idx_t> &run, std::vector<double> &rx, idx_t n_cols, double radius) {
        AnofoxMlDoubles counts {nullptr, 0}, dist {nullptr, 0}, idx {nullptr, 0};
        Check(anofox_ml_radius_neighbors(reinterpret_cast<const uint8_t *>(model.GetData()), model.GetSize(),
                                         rx.data(), run.size(), n_cols, radius, &counts, &dist, &idx),
              "ml_radius_neighbors");
        size_t at = 0;
        for (idx_t r = 0; r < run.size(); r++) {
            vector<Value> indices, distances;
            for (size_t j = 0; j < static_cast<size_t>(counts.data[r]); j++, at++) {
                indices.push_back(Value::BIGINT(static_cast<int64_t>(idx.data[at])));
                distances.push_back(Value::DOUBLE(dist.data[at]));
            }
            child_list_t<Value> fields;
            fields.emplace_back("indices", Value::LIST(LogicalType(LogicalTypeId::BIGINT), std::move(indices)));
            fields.emplace_back("distances", Value::LIST(LogicalType(LogicalTypeId::DOUBLE), std::move(distances)));
            rows_out.emplace_back(run[r], Value::STRUCT(std::move(fields)));
        }
        anofox_ml_free_doubles(counts);
        anofox_ml_free_doubles(dist);
        anofox_ml_free_doubles(idx);
    };
    ApplyBatchedWith(args, "ml_radius_neighbors", result,
                     [&](string_t model, std::vector<double> &x, std::vector<idx_t> &rows, idx_t n_cols) {
                         if (args.ColumnCount() < 3) {
                             search(model, rows, x, n_cols, std::nan(""));
                             return;
                         }
                         ByAlpha(args, result, rows, x, n_cols,
                                 [&](std::vector<idx_t> &run, std::vector<double> &rx, double radius) {
                                     search(model, run, rx, n_cols, radius);
                                 });
                     });
    for (auto &row : rows_out) {
        result.SetValue(row.first, row.second);
    }
}

void MlPredictSetFunction(DataChunk &args, ExpressionState &state, Vector &result) {
    // Collect per row first: the list child vector is appended to in row order.
    std::vector<std::pair<idx_t, std::vector<std::string>>> sets;
    ApplyBatchedWith(
        args, "ml_predict_set", result,
        [&](string_t model, std::vector<double> &x, std::vector<idx_t> &rows, idx_t n_cols) {
            ByAlpha(args, result, rows, x, n_cols, [&](std::vector<idx_t> &run, std::vector<double> &rx, double alpha) {
                AnofoxMlStrings members {nullptr, 0};
                AnofoxMlDoubles lengths {nullptr, 0};
                Check(anofox_ml_predict_set(reinterpret_cast<const uint8_t *>(model.GetData()), model.GetSize(),
                                            rx.data(), run.size(), n_cols, alpha, &members, &lengths),
                      "ml_predict_set");
                size_t next = 0;
                for (idx_t r = 0; r < run.size(); r++) {
                    std::vector<std::string> set;
                    for (size_t j = 0; j < static_cast<size_t>(lengths.data[r]); j++) {
                        set.emplace_back(members.data[next++]);
                    }
                    sets.emplace_back(run[r], std::move(set));
                }
                anofox_ml_free_strings(members);
                anofox_ml_free_doubles(lengths);
            });
        });
    auto entries = compat::FlatData<list_entry_t>(result);
    idx_t offset = ListVector::GetListSize(result);
    for (auto &row : sets) {
        entries[row.first] = list_entry_t(offset, row.second.size());
        for (auto &m : row.second) {
            ListVector::PushBack(result, Value(m));
        }
        offset += row.second.size();
    }
}

//===--------------------------------------------------------------------===//
// Aggregates over (model BLOB, y DOUBLE | VARCHAR, x DOUBLE[] [, options]):
// ml_conformalize_agg(model, y, x) -> BLOB calibrates a fitted model on
// held-out rows (split conformal); ml_permutation_importance_agg(model, y, x
// [, options]) -> STRUCT(feature, importance_mean, importance_std)[].
//===--------------------------------------------------------------------===//
struct ConformalState {
    std::string *model;
    std::string *options;
    std::vector<double> *x;
    std::vector<double> *y;
    std::vector<std::string> *labels;
    idx_t n_rows;
    idx_t n_cols;
};

void ConformalInitialize(ConformalState &s) {
    s.model = new std::string();
    s.options = new std::string();
    s.x = new std::vector<double>();
    s.y = new std::vector<double>();
    s.labels = new std::vector<std::string>();
    s.n_rows = 0;
    s.n_cols = 0;
}

void ConformalDestroy(Vector &state_vector, AggregateInputData &, idx_t count) {
    auto states = FlatVector::GetData<ConformalState *>(state_vector);
    for (idx_t i = 0; i < count; i++) {
        delete states[i]->model;
        delete states[i]->options;
        delete states[i]->x;
        delete states[i]->y;
        delete states[i]->labels;
    }
}

// Rows of (model, y, x [, options]) for one model per group; also used by
// ml_warm_start_agg (options = params). FUNCTION names the aggregate in errors.
constexpr char kConformalize[] = "ml_conformalize_agg";
constexpr char kWarmStart[] = "ml_warm_start_agg";
constexpr char kPartialFit[] = "ml_partial_fit_agg";

// Without HAS_Y the inputs are (model, x [, options]) (ml_partial_fit_agg
// of the unsupervised kinds).
template <bool LABELS, const char *FUNCTION = kConformalize, bool HAS_Y = true>
void ConformalUpdate(Vector inputs[], AggregateInputData &, idx_t input_count, Vector &state_vector, idx_t count) {
    constexpr idx_t X = HAS_Y ? 2 : 1;
    UnifiedVectorFormat model_data, y_data, x_data, options_data, sdata;
    if (input_count > X + 1) {
        inputs[X + 1].ToUnifiedFormat(count, options_data);
    }
    inputs[0].ToUnifiedFormat(count, model_data);
    if (HAS_Y) {
        inputs[1].ToUnifiedFormat(count, y_data);
    }
    inputs[X].ToUnifiedFormat(count, x_data);
    state_vector.ToUnifiedFormat(count, sdata);
    auto models = UnifiedVectorFormat::GetData<string_t>(model_data);
    auto lists = UnifiedVectorFormat::GetData<list_entry_t>(x_data);
    auto &child = compat::ListChild(inputs[X]);
    UnifiedVectorFormat child_data;
    child.ToUnifiedFormat(ListVector::GetListSize(inputs[X]), child_data);
    auto values = UnifiedVectorFormat::GetData<double>(child_data);
    auto states = UnifiedVectorFormat::GetData<ConformalState *>(sdata);
    for (idx_t i = 0; i < count; i++) {
        auto &s = *states[sdata.sel->get_index(i)];
        auto mi = model_data.sel->get_index(i);
        auto yi = HAS_Y ? y_data.sel->get_index(i) : 0;
        auto xi = x_data.sel->get_index(i);
        if (!model_data.validity.RowIsValid(mi) || (HAS_Y && !y_data.validity.RowIsValid(yi)) ||
            !x_data.validity.RowIsValid(xi) || HasNullElement(child_data, lists[xi])) {
            continue;
        }
        const auto &entry = lists[xi];
        if (s.n_rows == 0) {
            *s.model = models[mi].GetString();
            s.n_cols = entry.length;
            if (input_count > X + 1) {
                auto oi = options_data.sel->get_index(i);
                if (options_data.validity.RowIsValid(oi)) {
                    *s.options = UnifiedVectorFormat::GetData<string_t>(options_data)[oi].GetString();
                }
            }
        } else if (models[mi].GetSize() != s.model->size() ||
                   memcmp(models[mi].GetData(), s.model->data(), s.model->size()) != 0) {
            throw InvalidInputException("%s: every row of a group must carry the same model", FUNCTION);
        } else if (entry.length != s.n_cols) {
            throw InvalidInputException("%s: feature lists of different lengths", FUNCTION);
        }
        for (idx_t j = 0; j < entry.length; j++) {
            s.x->push_back(values[child_data.sel->get_index(entry.offset + j)]);
        }
        if (HAS_Y && LABELS) {
            s.labels->push_back(UnifiedVectorFormat::GetData<string_t>(y_data)[yi].GetString());
        } else if (HAS_Y) {
            s.y->push_back(UnifiedVectorFormat::GetData<double>(y_data)[yi]);
        }
        s.n_rows++;
    }
}

template <const char *FUNCTION = kConformalize>
void ConformalCombine(Vector &source_vector, Vector &target_vector, AggregateInputData &, idx_t count) {
    auto sources = FlatVector::GetData<ConformalState *>(source_vector);
    auto targets = FlatVector::GetData<ConformalState *>(target_vector);
    for (idx_t i = 0; i < count; i++) {
        auto &src = *sources[i];
        auto &tgt = *targets[i];
        if (src.n_rows == 0) {
            continue;
        }
        if (tgt.n_rows == 0) {
            *tgt.model = *src.model;
            *tgt.options = *src.options;
            tgt.n_cols = src.n_cols;
        } else if (*tgt.model != *src.model) {
            throw InvalidInputException("%s: every row of a group must carry the same model", FUNCTION);
        } else if (tgt.n_cols != src.n_cols) {
            throw InvalidInputException("%s: feature lists of different lengths", FUNCTION);
        }
        tgt.x->insert(tgt.x->end(), src.x->begin(), src.x->end());
        tgt.y->insert(tgt.y->end(), src.y->begin(), src.y->end());
        tgt.labels->insert(tgt.labels->end(), src.labels->begin(), src.labels->end());
        tgt.n_rows += src.n_rows;
    }
}

//===--------------------------------------------------------------------===//
// ml_warm_start_agg(model BLOB, y DOUBLE | VARCHAR, x DOUBLE[] [, params VARCHAR]) -> BLOB
// ml_partial_fit_agg(model BLOB, [y DOUBLE | VARCHAR,] x DOUBLE[] [, params VARCHAR]) -> BLOB
// Continue training a stored model on the group's rows: more boosting stages
// / MLP epochs (warm start), or one more batch (partial fit).
//===--------------------------------------------------------------------===//
template <const char *FUNCTION, bool PARTIAL>
void ContinueFinalize(Vector &state_vector, compat::FinalizeInput &aggr, Vector &result, idx_t count, idx_t offset) {
    auto states = FlatVector::GetData<ConformalState *>(state_vector);
    for (idx_t i = 0; i < count; i++) {
        auto &s = *states[i];
        idx_t row = i + offset;
        if (s.n_rows == 0) {
            FlatVector::SetNull(result, row, true);
            continue;
        }
        CaptureUse(FUNCTION);
        AnofoxMlBytes blob {nullptr, 0};
        std::vector<const char *> labels;
        for (const auto &l : *s.labels) {
            labels.push_back(l.c_str());
        }
        const bool has_labels = !s.labels->empty();
        auto run = PARTIAL ? anofox_ml_partial_fit : anofox_ml_warm_start;
        Check(run(reinterpret_cast<const uint8_t *>(s.model->data()), s.model->size(), s.options->c_str(), s.x->data(),
                  s.n_rows, s.n_cols, has_labels || s.y->empty() ? nullptr : s.y->data(),
                  has_labels ? labels.data() : nullptr, FitThreads(aggr), &blob),
              FUNCTION);
        compat::FlatData<string_t>(result)[row] =
            StringVector::AddStringOrBlob(result, reinterpret_cast<const char *>(blob.data), blob.len);
        anofox_ml_free_bytes(blob);
    }
}

void ConformalFinalize(Vector &state_vector, compat::FinalizeInput &, Vector &result, idx_t count, idx_t offset) {
    auto states = FlatVector::GetData<ConformalState *>(state_vector);
    for (idx_t i = 0; i < count; i++) {
        auto &s = *states[i];
        idx_t row = i + offset;
        if (s.n_rows == 0) {
            FlatVector::SetNull(result, row, true);
            continue;
        }
        CaptureUse("ml_conformalize_agg");
        AnofoxMlBytes blob {nullptr, 0};
        auto model = reinterpret_cast<const uint8_t *>(s.model->data());
        if (!s.labels->empty()) {
            std::vector<const char *> labels;
            for (const auto &l : *s.labels) {
                labels.push_back(l.c_str());
            }
            Check(anofox_ml_conformalize_labels(model, s.model->size(), s.x->data(), s.n_rows, s.n_cols,
                                                labels.data(), &blob),
                  "ml_conformalize_agg");
        } else {
            Check(anofox_ml_conformalize(model, s.model->size(), s.x->data(), s.n_rows, s.n_cols, s.y->data(), &blob),
                  "ml_conformalize_agg");
        }
        compat::FlatData<string_t>(result)[row] =
            StringVector::AddStringOrBlob(result, reinterpret_cast<const char *>(blob.data), blob.len);
        anofox_ml_free_bytes(blob);
    }
}

//===--------------------------------------------------------------------===//
// Outputs over a set of rows (#111), as aggregates (model BLOB, x DOUBLE[] [, options VARCHAR]):
// ml_bic / ml_aic / ml_perplexity -> DOUBLE; ml_predict_cov_agg -> DOUBLE[][] (n x n);
// ml_sample_y_agg -> DOUBLE[][] (one list of draws per row; options n_samples, seed).
// Rows are in input order: use ORDER BY inside the aggregate.
//===--------------------------------------------------------------------===//
// Row-major n x cols values as DOUBLE[][] (defined with the model outputs).
Value RowsValue(const AnofoxMlDoubles &out, size_t cols);

constexpr char kBic[] = "ml_bic";
constexpr char kAic[] = "ml_aic";
constexpr char kPerplexity[] = "ml_perplexity";
constexpr char kPredictCov[] = "ml_predict_cov_agg";
constexpr char kSampleY[] = "ml_sample_y_agg";
constexpr char kBicMethod[] = "bic";
constexpr char kAicMethod[] = "aic";
constexpr char kPerplexityMethod[] = "perplexity";
constexpr char kPredictCovMethod[] = "predict_cov";
constexpr char kSampleYMethod[] = "sample_y";

template <const char *FUNCTION, const char *METHOD>
void RowsOutputFinalize(Vector &state_vector, compat::FinalizeInput &, Vector &result, idx_t count, idx_t offset) {
    auto states = FlatVector::GetData<ConformalState *>(state_vector);
    const bool scalar = result.GetType().id() == LogicalTypeId::DOUBLE;
    for (idx_t i = 0; i < count; i++) {
        auto &s = *states[i];
        idx_t row = i + offset;
        if (s.n_rows == 0) {
            FlatVector::SetNull(result, row, true);
            continue;
        }
        CaptureUse(FUNCTION);
        AnofoxMlDoubles out {nullptr, 0};
        size_t cols = 0;
        Check(anofox_ml_rows_output(reinterpret_cast<const uint8_t *>(s.model->data()), s.model->size(), METHOD,
                                    s.x->data(), s.n_rows, s.n_cols, s.options->c_str(), &out, &cols),
              FUNCTION);
        Value v = scalar ? Value::DOUBLE(out.data[0]) : RowsValue(out, cols);
        anofox_ml_free_doubles(out);
        result.SetValue(row, v);
    }
}

void ImportanceFinalize(Vector &state_vector, compat::FinalizeInput &, Vector &result, idx_t count, idx_t offset) {
    auto states = FlatVector::GetData<ConformalState *>(state_vector);
    auto entries = compat::FlatData<list_entry_t>(result);
    for (idx_t i = 0; i < count; i++) {
        auto &s = *states[i];
        idx_t row = i + offset;
        if (s.n_rows == 0) {
            FlatVector::SetNull(result, row, true);
            continue;
        }
        CaptureUse("ml_permutation_importance_agg");
        std::vector<const char *> labels;
        for (const auto &l : *s.labels) {
            labels.push_back(l.c_str());
        }
        AnofoxMlDoubles out {nullptr, 0};
        Check(anofox_ml_permutation_importance(reinterpret_cast<const uint8_t *>(s.model->data()), s.model->size(),
                                               s.x->data(), s.n_rows, s.n_cols,
                                               s.labels->empty() ? s.y->data() : nullptr,
                                               s.labels->empty() ? nullptr : labels.data(), s.options->c_str(), &out),
              "ml_permutation_importance_agg");
        idx_t list_offset = ListVector::GetListSize(result);
        ListVector::Reserve(result, list_offset + s.n_cols);
        auto &structs = compat::ListChild(result);
        auto feature = compat::FlatData<int32_t>(compat::StructField(structs, 0));
        auto mean = compat::FlatData<double>(compat::StructField(structs, 1));
        auto stddev = compat::FlatData<double>(compat::StructField(structs, 2));
        for (idx_t j = 0; j < s.n_cols; j++) {
            feature[list_offset + j] = static_cast<int32_t>(j + 1); // 1-based, as x[feature]
            mean[list_offset + j] = out.data[2 * j];
            stddev[list_offset + j] = out.data[2 * j + 1];
        }
        anofox_ml_free_doubles(out);
        ListVector::SetListSize(result, list_offset + s.n_cols);
        entries[row] = list_entry_t(list_offset, s.n_cols);
    }
}

//===--------------------------------------------------------------------===//
// ml_transform(encoder BLOB, x VARCHAR[]) -> DOUBLE[] (categorical encoders)
//===--------------------------------------------------------------------===//
void MlEncodeFunction(DataChunk &args, ExpressionState &state, Vector &result) {
    idx_t count = args.size();
    UnifiedVectorFormat model_data, x_data;
    args.data[0].ToUnifiedFormat(count, model_data);
    args.data[1].ToUnifiedFormat(count, x_data);
    auto models = UnifiedVectorFormat::GetData<string_t>(model_data);
    auto lists = UnifiedVectorFormat::GetData<list_entry_t>(x_data);
    auto &child = compat::ListChild(args.data[1]);
    UnifiedVectorFormat child_data;
    child.ToUnifiedFormat(ListVector::GetListSize(args.data[1]), child_data);
    auto values = UnifiedVectorFormat::GetData<string_t>(child_data);
    result.SetVectorType(VectorType::FLAT_VECTOR);
    CaptureUse("ml_transform");

    std::vector<std::pair<idx_t, std::vector<double>>> rows_out;
    std::vector<idx_t> rows;
    std::vector<std::string> x;
    string_t current;
    idx_t n_cols = 0;
    auto flush = [&]() {
        if (rows.empty()) {
            return;
        }
        std::vector<const char *> ptrs;
        for (const auto &v : x) {
            ptrs.push_back(v.c_str());
        }
        AnofoxMlDoubles out {nullptr, 0};
        size_t out_cols = 0;
        Check(anofox_ml_encode(reinterpret_cast<const uint8_t *>(current.GetData()), current.GetSize(), ptrs.data(),
                               rows.size(), n_cols, &out, &out_cols),
              "ml_transform");
        for (idx_t r = 0; r < rows.size(); r++) {
            rows_out.emplace_back(rows[r], std::vector<double>(out.data + r * out_cols, out.data + (r + 1) * out_cols));
        }
        anofox_ml_free_doubles(out);
        rows.clear();
        x.clear();
    };
    for (idx_t i = 0; i < count; i++) {
        auto mi = model_data.sel->get_index(i);
        auto xi = x_data.sel->get_index(i);
        if (!model_data.validity.RowIsValid(mi) || !x_data.validity.RowIsValid(xi) ||
            HasNullElement(child_data, lists[xi])) {
            FlatVector::SetNull(result, i, true);
            continue;
        }
        const auto &model = models[mi];
        const auto &entry = lists[xi];
        bool same = !rows.empty() && model.GetSize() == current.GetSize() &&
                    memcmp(model.GetData(), current.GetData(), model.GetSize()) == 0;
        if (!same || entry.length != n_cols) {
            flush();
            current = model;
            n_cols = entry.length;
        }
        for (idx_t j = 0; j < entry.length; j++) {
            x.push_back(values[child_data.sel->get_index(entry.offset + j)].GetString());
        }
        rows.push_back(i);
    }
    flush();
    auto entries = compat::FlatData<list_entry_t>(result);
    idx_t offset = ListVector::GetListSize(result);
    for (auto &r : rows_out) {
        entries[r.first] = list_entry_t(offset, r.second.size());
        for (double d : r.second) {
            ListVector::PushBack(result, Value::DOUBLE(d));
        }
        offset += r.second.size();
    }
    if (args.AllConstant()) {
        result.SetVectorType(VectorType::CONSTANT_VECTOR);
    }
}

//===--------------------------------------------------------------------===//
// ml_transform(model BLOB, text VARCHAR) -> DOUBLE[] (text vectorizers)
//===--------------------------------------------------------------------===//
void MlTransformTextFunction(DataChunk &args, ExpressionState &state, Vector &result) {
    idx_t count = args.size();
    UnifiedVectorFormat model_data, text_data;
    args.data[0].ToUnifiedFormat(count, model_data);
    args.data[1].ToUnifiedFormat(count, text_data);
    auto models = UnifiedVectorFormat::GetData<string_t>(model_data);
    auto texts = UnifiedVectorFormat::GetData<string_t>(text_data);
    result.SetVectorType(VectorType::FLAT_VECTOR);
    CaptureUse("ml_transform");

    // Consecutive rows with the same model are encoded in one call.
    std::vector<std::pair<idx_t, std::vector<double>>> rows_out;
    std::vector<idx_t> rows;
    std::vector<std::string> docs;
    string_t current;
    auto flush = [&]() {
        if (rows.empty()) {
            return;
        }
        std::vector<const char *> ptrs;
        for (const auto &d : docs) {
            ptrs.push_back(d.c_str());
        }
        AnofoxMlDoubles out {nullptr, 0};
        size_t out_cols = 0;
        Check(anofox_ml_transform_text(reinterpret_cast<const uint8_t *>(current.GetData()), current.GetSize(),
                                       ptrs.data(), rows.size(), &out, &out_cols),
              "ml_transform");
        for (idx_t r = 0; r < rows.size(); r++) {
            rows_out.emplace_back(rows[r], std::vector<double>(out.data + r * out_cols, out.data + (r + 1) * out_cols));
        }
        anofox_ml_free_doubles(out);
        rows.clear();
        docs.clear();
    };
    for (idx_t i = 0; i < count; i++) {
        auto mi = model_data.sel->get_index(i);
        auto ti = text_data.sel->get_index(i);
        if (!model_data.validity.RowIsValid(mi) || !text_data.validity.RowIsValid(ti)) {
            FlatVector::SetNull(result, i, true);
            continue;
        }
        const auto &model = models[mi];
        bool same = !rows.empty() && model.GetSize() == current.GetSize() &&
                    memcmp(model.GetData(), current.GetData(), model.GetSize()) == 0;
        if (!same) {
            flush();
            current = model;
        }
        docs.push_back(texts[ti].GetString());
        rows.push_back(i);
    }
    flush();
    auto entries = compat::FlatData<list_entry_t>(result);
    idx_t offset = ListVector::GetListSize(result);
    for (auto &r : rows_out) {
        entries[r.first] = list_entry_t(offset, r.second.size());
        for (double d : r.second) {
            ListVector::PushBack(result, Value::DOUBLE(d));
        }
        offset += r.second.size();
    }
    if (args.AllConstant()) {
        result.SetVectorType(VectorType::CONSTANT_VECTOR);
    }
}

//===--------------------------------------------------------------------===//
// ml_predict(model BLOB, x DOUBLE[]) -> DOUBLE
//===--------------------------------------------------------------------===//
void MlPredictFunction(DataChunk &args, ExpressionState &state, Vector &result) {
    auto out = compat::FlatData<double>(result);
    ApplyBatched(args, "ml_predict", "predict", result, [&](idx_t row, const double *v, size_t n) {
        if (n != 1) {
            throw InvalidInputException(
                "ml_predict: the model predicts %llu targets per row; use ml_predict_targets (or ml_transform)",
                (unsigned long long)n);
        }
        out[row] = v[0];
    });
}

//===--------------------------------------------------------------------===//
// ml_predict_std(model BLOB, x DOUBLE[]) -> DOUBLE
// Standard deviation of the predictive distribution (GaussianProcessRegressor).
//===--------------------------------------------------------------------===//
void MlPredictStdFunction(DataChunk &args, ExpressionState &state, Vector &result) {
    auto out = compat::FlatData<double>(result);
    ApplyBatched(args, "ml_predict_std", "predict_std", result, [&](idx_t row, const double *v, size_t n) {
        if (n != 1) {
            throw InvalidInputException("ml_predict_std: the model returns %llu values per row",
                                        (unsigned long long)n);
        }
        out[row] = v[0];
    });
}

//===--------------------------------------------------------------------===//
// ml_predict(model BLOB, x DOUBLE[], offset DOUBLE) -> DOUBLE
// GLM predictions with an offset on the link scale; a NULL offset gives NULL.
//===--------------------------------------------------------------------===//
void MlPredictOffsetFunction(DataChunk &args, ExpressionState &state, Vector &result) {
    auto out = compat::FlatData<double>(result);
    UnifiedVectorFormat off_data;
    args.data[2].ToUnifiedFormat(args.size(), off_data);
    auto offsets = UnifiedVectorFormat::GetData<double>(off_data);
    ApplyBatchedWith(args, "ml_predict", result,
                     [&](string_t model, std::vector<double> &x, std::vector<idx_t> &rows, idx_t n_cols) {
                         std::vector<idx_t> run;
                         std::vector<double> rx, off;
                         for (idx_t r = 0; r < rows.size(); r++) {
                             auto oi = off_data.sel->get_index(rows[r]);
                             if (!off_data.validity.RowIsValid(oi)) {
                                 FlatVector::SetNull(result, rows[r], true);
                                 continue;
                             }
                             run.push_back(rows[r]);
                             rx.insert(rx.end(), x.begin() + r * n_cols, x.begin() + (r + 1) * n_cols);
                             off.push_back(offsets[oi]);
                         }
                         if (run.empty()) {
                             return;
                         }
                         AnofoxMlDoubles o {nullptr, 0};
                         Check(anofox_ml_predict_offset(reinterpret_cast<const uint8_t *>(model.GetData()),
                                                        model.GetSize(), rx.data(), run.size(), n_cols, off.data(),
                                                        &o),
                               "ml_predict");
                         for (idx_t r = 0; r < run.size(); r++) {
                             out[run[r]] = o.data[r];
                         }
                         anofox_ml_free_doubles(o);
                     });
}

//===--------------------------------------------------------------------===//
// ml_predict / ml_predict_label / ml_predict_proba
//   (model BLOB, x DOUBLE[], text VARCHAR[], embeddings DOUBLE[][])
// Models fitted with ml_fit_with_features_agg; a NULL text or embedding gives
// NULL. `call(model, x, rows, n_cols, texts, n_text, emb, dims)` runs one
// batch of rows with equal text count and embedding widths.
//===--------------------------------------------------------------------===//
template <class CALL>
void ApplyFeatures(DataChunk &args, const char *function, Vector &result, CALL &&call) {
    SideReader side(args.data[2], args.data[3], args.size());
    ApplyBatchedWith(args, function, result,
                     [&](string_t model, std::vector<double> &x, std::vector<idx_t> &rows, idx_t n_cols) {
                         std::vector<idx_t> run;
                         std::vector<double> rx, emb;
                         std::vector<std::string> texts;
                         std::vector<size_t> dims, row_dims;
                         idx_t n_text = 0;
                         auto flush = [&]() {
                             if (!run.empty()) {
                                 std::vector<const char *> t;
                                 t.reserve(texts.size());
                                 for (const auto &v : texts) {
                                     t.push_back(v.c_str());
                                 }
                                 call(model, rx, run, n_cols, t, n_text, emb, dims);
                             }
                             run.clear();
                             rx.clear();
                             emb.clear();
                             texts.clear();
                         };
                         for (idx_t r = 0; r < rows.size(); r++) {
                             std::vector<std::string> row_texts;
                             std::vector<double> row_emb;
                             if (!side.Read(rows[r], row_texts, row_emb, row_dims)) {
                                 FlatVector::SetNull(result, rows[r], true);
                                 continue;
                             }
                             if (!run.empty() && (row_texts.size() != n_text || row_dims != dims)) {
                                 flush();
                             }
                             n_text = row_texts.size();
                             dims = row_dims;
                             run.push_back(rows[r]);
                             rx.insert(rx.end(), x.begin() + r * n_cols, x.begin() + (r + 1) * n_cols);
                             texts.insert(texts.end(), row_texts.begin(), row_texts.end());
                             emb.insert(emb.end(), row_emb.begin(), row_emb.end());
                         }
                         flush();
                     });
}

void MlPredictFeaturesFunction(DataChunk &args, ExpressionState &state, Vector &result) {
    auto out = compat::FlatData<double>(result);
    ApplyFeatures(args, "ml_predict", result,
                  [&](string_t model, std::vector<double> &x, std::vector<idx_t> &rows, idx_t n_cols,
                      std::vector<const char *> &texts, idx_t n_text, std::vector<double> &emb,
                      std::vector<size_t> &dims) {
                      AnofoxMlDoubles o {nullptr, 0};
                      size_t cols = 0;
                      Check(anofox_ml_apply_features(reinterpret_cast<const uint8_t *>(model.GetData()),
                                                     model.GetSize(), "predict", x.data(), rows.size(), n_cols,
                                                     texts.data(), n_text, emb.data(), dims.data(), dims.size(), &o,
                                                     &cols),
                            "ml_predict");
                      if (cols != 1) {
                          anofox_ml_free_doubles(o);
                          throw InvalidInputException("ml_predict: the model predicts %llu targets per row",
                                                      (unsigned long long)cols);
                      }
                      for (idx_t r = 0; r < rows.size(); r++) {
                          out[rows[r]] = o.data[r];
                      }
                      anofox_ml_free_doubles(o);
                  });
}

void MlPredictLabelFeaturesFunction(DataChunk &args, ExpressionState &state, Vector &result) {
    auto out = compat::FlatData<string_t>(result);
    ApplyFeatures(args, "ml_predict_label", result,
                  [&](string_t model, std::vector<double> &x, std::vector<idx_t> &rows, idx_t n_cols,
                      std::vector<const char *> &texts, idx_t n_text, std::vector<double> &emb,
                      std::vector<size_t> &dims) {
                      AnofoxMlStrings labels {nullptr, 0};
                      Check(anofox_ml_predict_labels_features(reinterpret_cast<const uint8_t *>(model.GetData()),
                                                              model.GetSize(), x.data(), rows.size(), n_cols,
                                                              texts.data(), n_text, emb.data(), dims.data(),
                                                              dims.size(), &labels),
                            "ml_predict_label");
                      for (idx_t r = 0; r < rows.size(); r++) {
                          out[rows[r]] = StringVector::AddString(result, labels.data[r]);
                      }
                      anofox_ml_free_strings(labels);
                  });
}

void MlPredictProbaFeaturesFunction(DataChunk &args, ExpressionState &state, Vector &result) {
    // Collect per row first: the list child vector is appended to in row order.
    std::vector<std::pair<idx_t, std::vector<double>>> out;
    ApplyFeatures(args, "ml_predict_proba", result,
                  [&](string_t model, std::vector<double> &x, std::vector<idx_t> &rows, idx_t n_cols,
                      std::vector<const char *> &texts, idx_t n_text, std::vector<double> &emb,
                      std::vector<size_t> &dims) {
                      AnofoxMlDoubles o {nullptr, 0};
                      size_t cols = 0;
                      Check(anofox_ml_apply_features(reinterpret_cast<const uint8_t *>(model.GetData()),
                                                     model.GetSize(), "predict_proba", x.data(), rows.size(),
                                                     n_cols, texts.data(), n_text, emb.data(), dims.data(),
                                                     dims.size(), &o, &cols),
                            "ml_predict_proba");
                      for (idx_t r = 0; r < rows.size(); r++) {
                          out.emplace_back(rows[r], std::vector<double>(o.data + r * cols, o.data + (r + 1) * cols));
                      }
                      anofox_ml_free_doubles(o);
                  });
    std::sort(out.begin(), out.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
    auto entries = compat::FlatData<list_entry_t>(result);
    idx_t offset = ListVector::GetListSize(result);
    for (auto &r : out) {
        entries[r.first] = list_entry_t(offset, r.second.size());
        for (double d : r.second) {
            ListVector::PushBack(result, Value::DOUBLE(d));
        }
        offset += r.second.size();
    }
}

//===--------------------------------------------------------------------===//
// ml_predict_proba / ml_decision_function / ml_transform /
// ml_inverse_transform / ml_score_samples (model BLOB, x DOUBLE[]) -> DOUBLE[]
//===--------------------------------------------------------------------===//
scalar_function_t MakeListFunction(const char *function, const char *method) {
    return [function, method](DataChunk &args, ExpressionState &state, Vector &result) {
        // Collect per row first: the list child vector is appended to in row order.
        std::vector<std::pair<idx_t, std::vector<double>>> rows;
        ApplyBatched(args, function, method, result, [&](idx_t row, const double *v, size_t n) {
            rows.emplace_back(row, std::vector<double>(v, v + n));
        });
        auto entries = compat::FlatData<list_entry_t>(result);
        idx_t offset = ListVector::GetListSize(result);
        const bool integers = ListType::GetChildType(result.GetType()).id() == LogicalTypeId::BIGINT;
        for (auto &r : rows) {
            entries[r.first] = list_entry_t(offset, r.second.size());
            for (double d : r.second) {
                ListVector::PushBack(result, integers ? Value::BIGINT(static_cast<int64_t>(d)) : Value::DOUBLE(d));
            }
            offset += r.second.size();
        }
        if (args.AllConstant()) {
            result.SetVectorType(VectorType::CONSTANT_VECTOR);
        }
    };
}

//===--------------------------------------------------------------------===//
// Model-level outputs (#111):
// ml_oob_prediction(model) -> DOUBLE[], ml_oob_decision_function(model) -> DOUBLE[][],
// ml_log_marginal_likelihood(model) -> DOUBLE, ml_sample(model, n [, seed]) -> DOUBLE[][]
//===--------------------------------------------------------------------===//
Value RowsValue(const AnofoxMlDoubles &out, size_t cols) {
    vector<Value> rows;
    for (size_t r = 0; cols && r < out.len / cols; r++) {
        vector<Value> row;
        for (size_t c = 0; c < cols; c++) {
            row.push_back(Value::DOUBLE(out.data[r * cols + c]));
        }
        rows.push_back(Value::LIST(LogicalType(LogicalTypeId::DOUBLE), std::move(row)));
    }
    return Value::LIST(LogicalType::LIST(LogicalType(LogicalTypeId::DOUBLE)), std::move(rows));
}

scalar_function_t MakeModelOutputFunction(const char *function, const char *method) {
    return [function, method](DataChunk &args, ExpressionState &state, Vector &result) {
        CaptureUse(function);
        const std::string m = method;
        for (idx_t i = 0; i < args.size(); i++) {
            auto model = args.data[0].GetValue(i);
            Value n = args.ColumnCount() > 1 ? args.data[1].GetValue(i) : Value::BIGINT(0);
            Value seed = args.ColumnCount() > 2 ? args.data[2].GetValue(i) : Value::BIGINT(0);
            if (model.IsNull() || n.IsNull() || seed.IsNull()) {
                result.SetValue(i, Value(result.GetType()));
                continue;
            }
            if (n.GetValue<int64_t>() < 0 || seed.GetValue<int64_t>() < 0) {
                throw InvalidInputException("%s: n and seed must be non-negative", function);
            }
            const auto &blob = StringValue::Get(model);
            AnofoxMlDoubles out {nullptr, 0};
            size_t cols = 0;
            Check(anofox_ml_model_output(reinterpret_cast<const uint8_t *>(blob.data()), blob.size(), method,
                                         n.GetValue<int64_t>(), seed.GetValue<int64_t>(), &out, &cols),
                  function);
            Value v;
            if (m == "log_marginal_likelihood") {
                v = Value::DOUBLE(out.data[0]);
            } else if (m == "oob_prediction") {
                vector<Value> vals;
                for (size_t j = 0; j < out.len; j++) {
                    vals.push_back(Value::DOUBLE(out.data[j]));
                }
                v = Value::LIST(LogicalType(LogicalTypeId::DOUBLE), std::move(vals));
            } else {
                v = RowsValue(out, cols);
            }
            anofox_ml_free_doubles(out);
            result.SetValue(i, v);
        }
    };
}

//===--------------------------------------------------------------------===//
// ml_feature_names_out(model BLOB [, input_names VARCHAR[]]) -> VARCHAR[]
//===--------------------------------------------------------------------===//
void MlFeatureNamesOutFunction(DataChunk &args, ExpressionState &state, Vector &result) {
    CaptureUse("ml_feature_names_out");
    for (idx_t i = 0; i < args.size(); i++) {
        auto model = args.data[0].GetValue(i);
        Value names = args.ColumnCount() > 1 ? args.data[1].GetValue(i) : Value();
        if (model.IsNull() || (args.ColumnCount() > 1 && names.IsNull())) {
            result.SetValue(i, Value(result.GetType()));
            continue;
        }
        std::vector<std::string> input;
        std::vector<const char *> ptrs;
        if (!names.IsNull()) {
            for (const auto &n : ListValue::GetChildren(names)) {
                if (n.IsNull()) {
                    throw InvalidInputException("ml_feature_names_out: an input name is NULL");
                }
                input.push_back(n.GetValue<std::string>());
            }
            for (const auto &n : input) {
                ptrs.push_back(n.c_str());
            }
        }
        const auto &blob = StringValue::Get(model);
        AnofoxMlStrings out {nullptr, 0};
        Check(anofox_ml_feature_names_out(reinterpret_cast<const uint8_t *>(blob.data()), blob.size(),
                                          names.IsNull() ? nullptr : ptrs.data(), ptrs.size(), &out),
              "ml_feature_names_out");
        vector<Value> v;
        for (size_t j = 0; j < out.len; j++) {
            v.push_back(Value(out.data[j]));
        }
        anofox_ml_free_strings(out);
        result.SetValue(i, Value::LIST(LogicalType(LogicalTypeId::VARCHAR), std::move(v)));
    }
}

//===--------------------------------------------------------------------===//
// ml_model_fitted(model BLOB) -> VARCHAR (JSON of the fitted state)
//===--------------------------------------------------------------------===//
void MlModelFittedFunction(DataChunk &args, ExpressionState &state, Vector &result) {
    UnaryExecutor::Execute<string_t, string_t>(args.data[0], result, args.size(), [&](string_t blob) {
        char *json = nullptr;
        Check(anofox_ml_model_fitted(reinterpret_cast<const uint8_t *>(blob.GetData()), blob.GetSize(), &json),
              "ml_model_fitted");
        return StringVector::AddString(result, TakeString(json));
    });
}

//===--------------------------------------------------------------------===//
// Fitted arrays: ml_coefficients(model) -> STRUCT(coef DOUBLE[][], intercept DOUBLE[]),
// ml_cluster_centers(model) -> DOUBLE[][], ml_explained_variance_ratio(model) -> DOUBLE[],
// ml_feature_importances(model) -> DOUBLE[]
//===--------------------------------------------------------------------===//
// Read a fitted array; false when `optional` and the model has none.
bool ModelArray(const char *function, string_t blob, const char *keys, bool optional, std::vector<double> &data,
                size_t &rows, size_t &cols) {
    AnofoxMlDoubles out {nullptr, 0};
    char *err = anofox_ml_model_array(reinterpret_cast<const uint8_t *>(blob.GetData()), blob.GetSize(), keys, &out,
                                      &rows, &cols);
    if (err) {
        if (optional) {
            anofox_ml_free_string(err);
            return false;
        }
        Check(err, function);
    }
    data.assign(out.data, out.data + out.len);
    anofox_ml_free_doubles(out);
    return true;
}

Value MatrixValue(const std::vector<double> &data, size_t rows, size_t cols) {
    const auto D = LogicalType(LogicalTypeId::DOUBLE);
    vector<Value> out;
    for (size_t r = 0; r < rows; r++) {
        vector<Value> row;
        for (size_t c = 0; c < cols; c++) {
            row.push_back(Value::DOUBLE(data[r * cols + c]));
        }
        out.push_back(Value::LIST(D, std::move(row)));
    }
    return Value::LIST(LogicalType::LIST(D), std::move(out));
}

Value ListValue(const std::vector<double> &data) {
    vector<Value> out;
    for (double d : data) {
        out.push_back(Value::DOUBLE(d));
    }
    return Value::LIST(LogicalType(LogicalTypeId::DOUBLE), std::move(out));
}

template <class MAKE>
void ModelValueFunction(DataChunk &args, Vector &result, MAKE &&make) {
    UnifiedVectorFormat model_data;
    args.data[0].ToUnifiedFormat(args.size(), model_data);
    auto models = UnifiedVectorFormat::GetData<string_t>(model_data);
    for (idx_t i = 0; i < args.size(); i++) {
        auto mi = model_data.sel->get_index(i);
        result.SetValue(i, model_data.validity.RowIsValid(mi) ? make(models[mi]) : Value(result.GetType()));
    }
    if (args.AllConstant()) {
        result.SetVectorType(VectorType::CONSTANT_VECTOR);
    }
}

LogicalType CoefficientsType() {
    const auto D = LogicalType(LogicalTypeId::DOUBLE);
    child_list_t<LogicalType> fields;
    fields.emplace_back("coef", LogicalType::LIST(LogicalType::LIST(D)));
    fields.emplace_back("intercept", LogicalType::LIST(D));
    return LogicalType::STRUCT(std::move(fields));
}

void MlCoefficientsFunction(DataChunk &args, ExpressionState &, Vector &result) {
    ModelValueFunction(args, result, [](string_t blob) {
        std::vector<double> coef, intercept;
        size_t r = 0, c = 0, ir = 0, ic = 0;
        ModelArray("ml_coefficients", blob, "coef,weights", false, coef, r, c);
        bool has_intercept =
            ModelArray("ml_coefficients", blob, "intercept,intercepts,bias,biases", true, intercept, ir, ic);
        child_list_t<Value> fields;
        fields.emplace_back("coef", MatrixValue(coef, r, c));
        fields.emplace_back("intercept", has_intercept ? ListValue(intercept)
                                                       : Value(LogicalType::LIST(LogicalType(LogicalTypeId::DOUBLE))));
        return Value::STRUCT(std::move(fields));
    });
}

void MlClusterCentersFunction(DataChunk &args, ExpressionState &, Vector &result) {
    ModelValueFunction(args, result, [](string_t blob) {
        std::vector<double> data;
        size_t r = 0, c = 0;
        ModelArray("ml_cluster_centers", blob, "centroids,cluster_centers,subcluster_centers,means", false, data, r, c);
        return MatrixValue(data, r, c);
    });
}

LogicalType CovarianceType() {
    const auto D = LogicalType(LogicalTypeId::DOUBLE);
    child_list_t<LogicalType> fields;
    fields.emplace_back("location", LogicalType::LIST(D));
    fields.emplace_back("covariance", LogicalType::LIST(LogicalType::LIST(D)));
    fields.emplace_back("precision", LogicalType::LIST(LogicalType::LIST(D)));
    return LogicalType::STRUCT(std::move(fields));
}

// ml_covariance(model) -> STRUCT(location, covariance, precision) of a
// covariance estimator (EmpiricalCovariance, LedoitWolf, MinCovDet, ...,
// EllipticEnvelope).
void MlCovarianceFunction(DataChunk &args, ExpressionState &, Vector &result) {
    ModelValueFunction(args, result, [](string_t blob) {
        std::vector<double> location, covariance, precision;
        size_t lr = 0, lc = 0, cr = 0, cc = 0, pr = 0, pc = 0;
        ModelArray("ml_covariance", blob, "location", false, location, lr, lc);
        ModelArray("ml_covariance", blob, "covariance", false, covariance, cr, cc);
        ModelArray("ml_covariance", blob, "precision", false, precision, pr, pc);
        child_list_t<Value> fields;
        fields.emplace_back("location", ListValue(location));
        fields.emplace_back("covariance", MatrixValue(covariance, cr, cc));
        fields.emplace_back("precision", MatrixValue(precision, pr, pc));
        return Value::STRUCT(std::move(fields));
    });
}

void MlFeatureImportancesFunction(DataChunk &args, ExpressionState &, Vector &result) {
    ModelValueFunction(args, result, [](string_t blob) {
        std::vector<double> data;
        size_t r = 0, c = 0;
        ModelArray("ml_feature_importances", blob, "feature_importances", false, data, r, c);
        return ListValue(data);
    });
}

void MlExplainedVarianceRatioFunction(DataChunk &args, ExpressionState &, Vector &result) {
    ModelValueFunction(args, result, [](string_t blob) {
        std::vector<double> data;
        size_t r = 0, c = 0;
        ModelArray("ml_explained_variance_ratio", blob, "explained_variance_ratio", false, data, r, c);
        return ListValue(data);
    });
}

//===--------------------------------------------------------------------===//
// ml_model_info(model BLOB) -> STRUCT(kind, n_features, classes, capabilities,
//                                     params, format_version, crate_version, labels,
//                                     n_iter, inertia, oob_score)
//===--------------------------------------------------------------------===//
LogicalType ModelInfoType() {
    child_list_t<LogicalType> fields;
    fields.emplace_back("kind", LogicalType(LogicalTypeId::VARCHAR));
    fields.emplace_back("n_features", LogicalType(LogicalTypeId::BIGINT));
    fields.emplace_back("classes", LogicalType::LIST(LogicalType(LogicalTypeId::DOUBLE)));
    fields.emplace_back("capabilities", LogicalType::LIST(LogicalType(LogicalTypeId::VARCHAR)));
    fields.emplace_back("params", LogicalType(LogicalTypeId::VARCHAR));
    fields.emplace_back("format_version", LogicalType(LogicalTypeId::INTEGER));
    fields.emplace_back("crate_version", LogicalType(LogicalTypeId::VARCHAR));
    fields.emplace_back("labels", LogicalType::LIST(LogicalType(LogicalTypeId::VARCHAR)));
    fields.emplace_back("n_iter", LogicalType(LogicalTypeId::BIGINT));
    fields.emplace_back("inertia", LogicalType(LogicalTypeId::DOUBLE));
    fields.emplace_back("oob_score", LogicalType(LogicalTypeId::DOUBLE));
    return LogicalType::STRUCT(std::move(fields));
}

void MlModelInfoFunction(DataChunk &args, ExpressionState &state, Vector &result) {
    idx_t count = args.size();
    UnifiedVectorFormat model_data;
    args.data[0].ToUnifiedFormat(count, model_data);
    auto models = UnifiedVectorFormat::GetData<string_t>(model_data);
    for (idx_t i = 0; i < count; i++) {
        auto mi = model_data.sel->get_index(i);
        if (!model_data.validity.RowIsValid(mi)) {
            result.SetValue(i, Value(ModelInfoType()));
            continue;
        }
        AnofoxMlModelInfo info {};
        Check(anofox_ml_model_info(reinterpret_cast<const uint8_t *>(models[mi].GetData()), models[mi].GetSize(),
                                   &info),
              "ml_model_info");
        Value classes(LogicalType::LIST(LogicalType(LogicalTypeId::DOUBLE)));
        if (info.classes.data) {
            vector<Value> c;
            for (size_t j = 0; j < info.classes.len; j++) {
                c.push_back(Value::DOUBLE(info.classes.data[j]));
            }
            classes = Value::LIST(LogicalType(LogicalTypeId::DOUBLE), std::move(c));
        }
        vector<Value> caps;
        std::string all(info.capabilities ? info.capabilities : "");
        for (size_t start = 0; start < all.size();) {
            size_t end = all.find('\n', start);
            if (end == std::string::npos) {
                end = all.size();
            }
            caps.push_back(Value(all.substr(start, end - start)));
            start = end + 1;
        }
        child_list_t<Value> fields;
        fields.emplace_back("kind", Value(info.kind ? info.kind : ""));
        fields.emplace_back("n_features", Value::BIGINT(info.n_features));
        fields.emplace_back("classes", std::move(classes));
        fields.emplace_back("capabilities", Value::LIST(LogicalType(LogicalTypeId::VARCHAR), std::move(caps)));
        fields.emplace_back("params", Value(info.params ? info.params : ""));
        fields.emplace_back("format_version", Value::INTEGER(info.format_version));
        fields.emplace_back("crate_version", Value(info.crate_version ? info.crate_version : ""));
        vector<Value> labels;
        for (size_t j = 0; j < info.labels.len; j++) {
            labels.push_back(Value(info.labels.data[j]));
        }
        fields.emplace_back("labels", Value::LIST(LogicalType(LogicalTypeId::VARCHAR), std::move(labels)));
        fields.emplace_back("n_iter", std::isnan(info.n_iter) ? Value(LogicalType(LogicalTypeId::BIGINT))
                                                              : Value::BIGINT(static_cast<int64_t>(info.n_iter)));
        auto nullable = [](double v) { return std::isnan(v) ? Value(LogicalType(LogicalTypeId::DOUBLE)) : Value::DOUBLE(v); };
        fields.emplace_back("inertia", nullable(info.inertia));
        fields.emplace_back("oob_score", nullable(info.oob_score));
        anofox_ml_free_model_info(info);
        result.SetValue(i, Value::STRUCT(std::move(fields)));
    }
    if (args.AllConstant()) {
        result.SetVectorType(VectorType::CONSTANT_VECTOR);
    }
}

} // anonymous namespace

void RegisterMlFunctions(ExtensionLoader &loader) {
    loader.RegisterFunction(ScalarFunction("ml_version", {}, LogicalType(LogicalTypeId::VARCHAR), MlVersionFunction));
    const auto BL = LogicalType(LogicalTypeId::BLOB), DL = LogicalType(LogicalTypeId::DOUBLE);
    const auto VL = LogicalType(LogicalTypeId::VARCHAR);
    loader.RegisterFunction(Fallible(ScalarFunction("ml_model_kind", {BL}, VL, MlModelKindFunction)));
    loader.RegisterFunction(Fallible(ScalarFunction("ml_model_export", {BL}, BL, MlModelExportFunction)));
    {
        ScalarFunctionSet import_set("ml_model_import");
        const auto IL = LogicalType(LogicalTypeId::BIGINT);
        import_set.AddFunction(Fallible(ScalarFunction({VL, BL, IL}, BL, MlModelImportFunction)));
        import_set.AddFunction(Fallible(ScalarFunction({VL, BL, IL, LogicalType::LIST(DL)}, BL, MlModelImportFunction)));
        import_set.AddFunction(Fallible(ScalarFunction({VL, BL, IL, LogicalType::LIST(VL)}, BL, MlModelImportFunction)));
        loader.RegisterFunction(import_set);
    }
    {
        ScalarFunctionSet kn("ml_kneighbors");
        const auto XL = LogicalType::LIST(LogicalType(LogicalTypeId::DOUBLE));
        kn.AddFunction(Fallible(ScalarFunction({BL, XL}, NeighborsType(), MlKneighborsFunction)));
        kn.AddFunction(Fallible(ScalarFunction({BL, XL, LogicalType(LogicalTypeId::DOUBLE)}, NeighborsType(),
                                               MlKneighborsFunction)));
        loader.RegisterFunction(kn);
    }
    loader.RegisterFunction(Fallible(ScalarFunction("ml_model_info", {BL}, ModelInfoType(), MlModelInfoFunction)));
    loader.RegisterFunction(
        Fallible(ScalarFunction("ml_coefficients", {BL}, CoefficientsType(), MlCoefficientsFunction)));
    loader.RegisterFunction(Fallible(ScalarFunction(
        "ml_cluster_centers", {BL}, LogicalType::LIST(LogicalType::LIST(DL)), MlClusterCentersFunction)));
    loader.RegisterFunction(Fallible(
        ScalarFunction("ml_explained_variance_ratio", {BL}, LogicalType::LIST(DL), MlExplainedVarianceRatioFunction)));
    loader.RegisterFunction(
        Fallible(ScalarFunction("ml_feature_importances", {BL}, LogicalType::LIST(DL), MlFeatureImportancesFunction)));
    loader.RegisterFunction(Fallible(ScalarFunction("ml_covariance", {BL}, CovarianceType(), MlCovarianceFunction)));
    loader.RegisterFunction(Fallible(ScalarFunction("ml_model_fitted", {BL}, VL, MlModelFittedFunction)));
    const vector<LogicalType> model_and_x {BL, LogicalType::LIST(DL)};
    const vector<LogicalType> model_x_side {BL, LogicalType::LIST(DL), LogicalType::LIST(VL),
                                            LogicalType::LIST(LogicalType::LIST(DL))};
    {
        ScalarFunctionSet predict_set("ml_predict");
        predict_set.AddFunction(Fallible(ScalarFunction(model_and_x, DL, MlPredictFunction)));
        predict_set.AddFunction(
            Fallible(ScalarFunction({BL, LogicalType::LIST(DL), DL}, DL, MlPredictOffsetFunction)));
        predict_set.AddFunction(Fallible(ScalarFunction(model_x_side, DL, MlPredictFeaturesFunction)));
        loader.RegisterFunction(predict_set);
    }
    {
        ScalarFunctionSet label_set("ml_predict_label");
        label_set.AddFunction(Fallible(ScalarFunction(model_and_x, VL, MlPredictLabelFunction)));
        label_set.AddFunction(Fallible(ScalarFunction(model_x_side, VL, MlPredictLabelFeaturesFunction)));
        loader.RegisterFunction(label_set);
    }
    loader.RegisterFunction(Fallible(ScalarFunction("ml_predict_std", model_and_x, DL, MlPredictStdFunction)));
    const vector<LogicalType> model_x_alpha {BL, LogicalType::LIST(DL), DL};
    loader.RegisterFunction(
        Fallible(ScalarFunction("ml_predict_interval", model_x_alpha, IntervalType(), MlPredictIntervalFunction)));
    loader.RegisterFunction(
        Fallible(ScalarFunction("ml_predict_set", model_x_alpha, LogicalType::LIST(VL), MlPredictSetFunction)));
    AggregateFunctionSet conformal_set("ml_conformalize_agg");
    for (bool labels : {false, true}) {
        AggregateFunction f(
            "ml_conformalize_agg",
            {LogicalType(LogicalTypeId::BLOB), LogicalType(labels ? LogicalTypeId::VARCHAR : LogicalTypeId::DOUBLE),
             LogicalType::LIST(LogicalType(LogicalTypeId::DOUBLE))},
            LogicalType(LogicalTypeId::BLOB), AggregateFunction::StateSize<ConformalState>,
            compat::StateInit<ConformalInitialize>, labels ? ConformalUpdate<true> : ConformalUpdate<false>,
            ConformalCombine<>, ConformalFinalize, FunctionNullHandling::SPECIAL_HANDLING, nullptr, nullptr,
            ConformalDestroy);
        conformal_set.AddFunction(f);
    }
    loader.RegisterFunction(conformal_set);
    AggregateFunctionSet warm_set("ml_warm_start_agg");
    for (bool labels : {false, true}) {
        for (bool params : {false, true}) {
            vector<LogicalType> args {LogicalType(LogicalTypeId::BLOB),
                                      LogicalType(labels ? LogicalTypeId::VARCHAR : LogicalTypeId::DOUBLE),
                                      LogicalType::LIST(LogicalType(LogicalTypeId::DOUBLE))};
            if (params) {
                args.push_back(LogicalType(LogicalTypeId::VARCHAR));
            }
            AggregateFunction f("ml_warm_start_agg", args, LogicalType(LogicalTypeId::BLOB),
                                AggregateFunction::StateSize<ConformalState>, compat::StateInit<ConformalInitialize>,
                                labels ? ConformalUpdate<true, kWarmStart> : ConformalUpdate<false, kWarmStart>,
                                ConformalCombine<kWarmStart>, ContinueFinalize<kWarmStart, false>, FunctionNullHandling::SPECIAL_HANDLING,
                                nullptr, compat::AggregateBind<FitBind>, ConformalDestroy);
            warm_set.AddFunction(f);
        }
    }
    loader.RegisterFunction(warm_set);
    AggregateFunctionSet partial_set("ml_partial_fit_agg");
    for (idx_t form = 0; form < 3; form++) { // 0: DOUBLE y, 1: VARCHAR y, 2: no y
        for (bool params : {false, true}) {
            vector<LogicalType> args {LogicalType(LogicalTypeId::BLOB)};
            if (form < 2) {
                args.push_back(LogicalType(form == 1 ? LogicalTypeId::VARCHAR : LogicalTypeId::DOUBLE));
            }
            args.push_back(LogicalType::LIST(LogicalType(LogicalTypeId::DOUBLE)));
            if (params) {
                args.push_back(LogicalType(LogicalTypeId::VARCHAR));
            }
            auto update = form == 0   ? ConformalUpdate<false, kPartialFit>
                          : form == 1 ? ConformalUpdate<true, kPartialFit>
                                      : ConformalUpdate<false, kPartialFit, false>;
            AggregateFunction f("ml_partial_fit_agg", args, LogicalType(LogicalTypeId::BLOB),
                                AggregateFunction::StateSize<ConformalState>,
                                compat::StateInit<ConformalInitialize>, update, ConformalCombine<kPartialFit>, ContinueFinalize<kPartialFit, true>,
                                FunctionNullHandling::SPECIAL_HANDLING, nullptr, compat::AggregateBind<FitBind>,
                                ConformalDestroy);
            partial_set.AddFunction(f);
        }
    }
    loader.RegisterFunction(partial_set);

    child_list_t<LogicalType> importance_fields;
    importance_fields.emplace_back("feature", LogicalType(LogicalTypeId::INTEGER));
    importance_fields.emplace_back("importance_mean", LogicalType(LogicalTypeId::DOUBLE));
    importance_fields.emplace_back("importance_std", LogicalType(LogicalTypeId::DOUBLE));
    const auto importance_type = LogicalType::LIST(LogicalType::STRUCT(std::move(importance_fields)));
    AggregateFunctionSet importance_set("ml_permutation_importance_agg");
    for (bool labels : {false, true}) {
        for (bool options : {false, true}) {
            vector<LogicalType> args {LogicalType(LogicalTypeId::BLOB),
                                      LogicalType(labels ? LogicalTypeId::VARCHAR : LogicalTypeId::DOUBLE),
                                      LogicalType::LIST(LogicalType(LogicalTypeId::DOUBLE))};
            if (options) {
                args.push_back(LogicalType(LogicalTypeId::VARCHAR));
            }
            AggregateFunction f("ml_permutation_importance_agg", args, importance_type,
                                AggregateFunction::StateSize<ConformalState>, compat::StateInit<ConformalInitialize>,
                                labels ? ConformalUpdate<true> : ConformalUpdate<false>, ConformalCombine<>,
                                ImportanceFinalize, FunctionNullHandling::SPECIAL_HANDLING, nullptr, nullptr,
                                ConformalDestroy);
            importance_set.AddFunction(f);
        }
    }
    loader.RegisterFunction(importance_set);
    {
        const auto XL = LogicalType::LIST(LogicalType(LogicalTypeId::DOUBLE));
        const auto MAT = LogicalType::LIST(XL);
        struct RowsSpec {
            const char *name;
            LogicalType result;
            aggregate_finalize_t finalize;
            aggregate_update_t update;
            aggregate_combine_t combine;
        };
        const RowsSpec rows_specs[] = {
            {kBic, LogicalType(LogicalTypeId::DOUBLE), RowsOutputFinalize<kBic, kBicMethod>,
             ConformalUpdate<false, kBic, false>, ConformalCombine<kBic>},
            {kAic, LogicalType(LogicalTypeId::DOUBLE), RowsOutputFinalize<kAic, kAicMethod>,
             ConformalUpdate<false, kAic, false>, ConformalCombine<kAic>},
            {kPerplexity, LogicalType(LogicalTypeId::DOUBLE), RowsOutputFinalize<kPerplexity, kPerplexityMethod>,
             ConformalUpdate<false, kPerplexity, false>, ConformalCombine<kPerplexity>},
            {kPredictCov, MAT, RowsOutputFinalize<kPredictCov, kPredictCovMethod>,
             ConformalUpdate<false, kPredictCov, false>, ConformalCombine<kPredictCov>},
            {kSampleY, MAT, RowsOutputFinalize<kSampleY, kSampleYMethod>, ConformalUpdate<false, kSampleY, false>, ConformalCombine<kSampleY>},
        };
        for (const auto &spec : rows_specs) {
            AggregateFunctionSet set(spec.name);
            for (bool options : {false, true}) {
                // (model, x [, options]); the group's rows share one model
                vector<LogicalType> args {LogicalType(LogicalTypeId::BLOB), XL};
                if (options) {
                    args.push_back(LogicalType(LogicalTypeId::VARCHAR));
                }
                AggregateFunction f(spec.name, args, spec.result, AggregateFunction::StateSize<ConformalState>,
                                    compat::StateInit<ConformalInitialize>, spec.update, spec.combine,
                                    spec.finalize, FunctionNullHandling::SPECIAL_HANDLING, nullptr, nullptr,
                                    ConformalDestroy);
                set.AddFunction(f);
            }
            loader.RegisterFunction(set);
        }
    }
    {
        ScalarFunctionSet proba_set("ml_predict_proba");
        proba_set.AddFunction(Fallible(ScalarFunction(model_and_x, LogicalType::LIST(DL),
                                                      MakeListFunction("ml_predict_proba", "predict_proba"))));
        proba_set.AddFunction(Fallible(ScalarFunction(model_x_side, LogicalType::LIST(DL), MlPredictProbaFeaturesFunction)));
        loader.RegisterFunction(proba_set);
    }
    const std::pair<const char *, const char *> list_functions[] = {
        {"ml_decision_function", "decision_function"},
{"ml_predict_log_proba", "predict_log_proba"}, {"ml_inverse_transform", "inverse_transform"},
        {"ml_transform_y", "transform_y"}, {"ml_predict_targets", "predict"},
        {"ml_score_samples", "score_samples"}, {"ml_staged_predict", "staged_predict"},
        {"ml_staged_predict_proba", "staged_predict_proba"},
        {"ml_staged_decision_function", "staged_decision_function"},
    };
    for (const auto &f : list_functions) {
        loader.RegisterFunction(
            Fallible(ScalarFunction(f.first, model_and_x, LogicalType::LIST(DL), MakeListFunction(f.first, f.second))));
    }
    loader.RegisterFunction(Fallible(ScalarFunction("ml_leaf_indices", model_and_x,
                                                    LogicalType::LIST(LogicalType(LogicalTypeId::BIGINT)),
                                                    MakeListFunction("ml_leaf_indices", "apply"))));
    {
        const auto XL = LogicalType::LIST(DL), MAT = LogicalType::LIST(LogicalType::LIST(DL));
        const auto BI = LogicalType(LogicalTypeId::BIGINT);
        loader.RegisterFunction(Fallible(ScalarFunction("ml_oob_prediction", {BL}, XL,
                                                        MakeModelOutputFunction("ml_oob_prediction", "oob_prediction"))));
        loader.RegisterFunction(Fallible(ScalarFunction(
            "ml_oob_decision_function", {BL}, MAT,
            MakeModelOutputFunction("ml_oob_decision_function", "oob_decision_function"))));
        loader.RegisterFunction(Fallible(ScalarFunction(
            "ml_log_marginal_likelihood", {BL}, DL,
            MakeModelOutputFunction("ml_log_marginal_likelihood", "log_marginal_likelihood"))));
        ScalarFunctionSet sample_set("ml_sample");
        sample_set.AddFunction(Fallible(ScalarFunction({BL, BI}, MAT, MakeModelOutputFunction("ml_sample", "sample"))));
        sample_set.AddFunction(
            Fallible(ScalarFunction({BL, BI, BI}, MAT, MakeModelOutputFunction("ml_sample", "sample"))));
        loader.RegisterFunction(sample_set);
        ScalarFunctionSet radius_set("ml_radius_neighbors");
        radius_set.AddFunction(Fallible(ScalarFunction({BL, XL}, NeighborsType(), MlRadiusNeighborsFunction)));
        radius_set.AddFunction(Fallible(ScalarFunction({BL, XL, DL}, NeighborsType(), MlRadiusNeighborsFunction)));
        loader.RegisterFunction(radius_set);
        ScalarFunctionSet names_set("ml_feature_names_out");
        names_set.AddFunction(Fallible(ScalarFunction({BL}, LogicalType::LIST(VL), MlFeatureNamesOutFunction)));
        names_set.AddFunction(
            Fallible(ScalarFunction({BL, LogicalType::LIST(VL)}, LogicalType::LIST(VL), MlFeatureNamesOutFunction)));
        loader.RegisterFunction(names_set);
    }
    ScalarFunctionSet transform_set("ml_transform");
    transform_set.AddFunction(
        Fallible(ScalarFunction(model_and_x, LogicalType::LIST(DL), MakeListFunction("ml_transform", "transform"))));
    transform_set.AddFunction(
        Fallible(ScalarFunction({BL, LogicalType::LIST(VL)}, LogicalType::LIST(DL), MlEncodeFunction)));
    transform_set.AddFunction(Fallible(ScalarFunction({BL, VL}, LogicalType::LIST(DL), MlTransformTextFunction)));
    loader.RegisterFunction(transform_set);
    loader.RegisterFunction(TableFunction("ml_estimators", {}, EstimatorsFunction, EstimatorsBind, EstimatorsInit));

    AggregateFunctionSet fit_set("ml_fit_agg");
    auto make_fit = [](vector<LogicalType> args, aggregate_update_t update) {
        AggregateFunction f("ml_fit_agg", std::move(args), LogicalType(LogicalTypeId::BLOB),
                            AggregateFunction::StateSize<FitState>, compat::StateInit<FitInitialize>, update,
                            FitCombine, FitFinalize, nullptr, compat::AggregateBind<FitBind>, FitDestroy);
        f.SetNullHandling(FunctionNullHandling::SPECIAL_HANDLING);
        return f;
    };
    const auto features = LogicalType::LIST(LogicalType(LogicalTypeId::DOUBLE));
    fit_set.AddFunction(make_fit({LogicalType(LogicalTypeId::VARCHAR), LogicalType(LogicalTypeId::DOUBLE), features}, FitUpdate<true>));
    fit_set.AddFunction(
        make_fit({LogicalType(LogicalTypeId::VARCHAR), LogicalType(LogicalTypeId::DOUBLE), features, LogicalType(LogicalTypeId::VARCHAR)}, FitUpdate<true>));
    fit_set.AddFunction(make_fit({LogicalType(LogicalTypeId::VARCHAR), features}, FitUpdate<false>));
    fit_set.AddFunction(make_fit({LogicalType(LogicalTypeId::VARCHAR), features, LogicalType(LogicalTypeId::VARCHAR)}, FitUpdate<false>));
    fit_set.AddFunction(make_fit(
        {LogicalType(LogicalTypeId::VARCHAR), LogicalType(LogicalTypeId::DOUBLE), features, LogicalType(LogicalTypeId::VARCHAR), LogicalType(LogicalTypeId::DOUBLE)},
        FitUpdate<true, true>));
    fit_set.AddFunction(
        make_fit({LogicalType(LogicalTypeId::VARCHAR), features, LogicalType(LogicalTypeId::VARCHAR), LogicalType(LogicalTypeId::DOUBLE)}, FitUpdate<false, true>));
    // String class labels.
    const auto V = LogicalType(LogicalTypeId::VARCHAR);
    fit_set.AddFunction(make_fit({V, V, features}, FitUpdate<true, false, true>));
    fit_set.AddFunction(make_fit({V, V, features, V}, FitUpdate<true, false, true>));
    fit_set.AddFunction(make_fit({V, V, features, V, LogicalType(LogicalTypeId::DOUBLE)}, FitUpdate<true, true, true>));
    AggregateFunctionSet tune_set("ml_tune_agg");
    for (bool labels : {false, true}) {
        for (bool options : {false, true}) {
            vector<LogicalType> args {V, LogicalType(labels ? LogicalTypeId::VARCHAR : LogicalTypeId::DOUBLE), features,
                                      V};
            if (options) {
                args.push_back(V);
            }
            AggregateFunction f("ml_tune_agg", args, TuneType(), AggregateFunction::StateSize<FitState>,
                                compat::StateInit<FitInitialize>, labels ? TuneUpdate<true> : TuneUpdate<false>,
                                FitCombine, TuneFinalize, nullptr, compat::AggregateBind<FitBind>, FitDestroy);
            f.SetNullHandling(FunctionNullHandling::SPECIAL_HANDLING);
            tune_set.AddFunction(f);
        }
    }
    loader.RegisterFunction(tune_set);
    AggregateFunctionSet rfe_set("ml_rfe_agg");
    for (bool labels : {false, true}) {
        for (idx_t extra = 0; extra <= 2; extra++) {
            vector<LogicalType> args {V, LogicalType(labels ? LogicalTypeId::VARCHAR : LogicalTypeId::DOUBLE), features};
            for (idx_t e = 0; e < extra; e++) {
                args.push_back(V); // params, options
            }
            AggregateFunction f("ml_rfe_agg", args, RfeType(), AggregateFunction::StateSize<FitState>,
                                compat::StateInit<FitInitialize>, labels ? RfeUpdate<true> : RfeUpdate<false>,
                                FitCombine, RfeFinalize, nullptr, compat::AggregateBind<FitBind>, FitDestroy);
            f.SetNullHandling(FunctionNullHandling::SPECIAL_HANDLING);
            rfe_set.AddFunction(f);
        }
    }
    loader.RegisterFunction(rfe_set);
    struct SelectSpec {
        const char *name; // the SQL function
        const char *method;
        aggregate_finalize_t finalize;
    };
    const SelectSpec selects[] = {
        {"ml_learning_curve_agg", kLearningCurve, SelectFinalize<kLearningCurve>},
        {"ml_validation_curve_agg", kValidationCurve, SelectFinalize<kValidationCurve>},
        {"ml_permutation_test_agg", kPermutationTest, SelectFinalize<kPermutationTest>},
        {"ml_nested_cv_agg", kNestedCv, SelectFinalize<kNestedCv>},
        {"ml_bootstrap_validate_agg", kBootstrapValidate, SelectFinalize<kBootstrapValidate>}};
    for (const auto &spec : selects) {
        const char *name = spec.name;
        AggregateFunctionSet set(name);
        for (bool labels : {false, true}) {
            for (idx_t extra = 0; extra <= 2; extra++) {
                vector<LogicalType> args {V, LogicalType(labels ? LogicalTypeId::VARCHAR : LogicalTypeId::DOUBLE),
                                          features};
                for (idx_t e = 0; e < extra; e++) {
                    args.push_back(V); // params, options
                }
                AggregateFunction f(name, args, SelectType(spec.method), AggregateFunction::StateSize<FitState>,
                                    compat::StateInit<FitInitialize>, labels ? RfeUpdate<true> : RfeUpdate<false>,
                                    FitCombine, spec.finalize, nullptr, compat::AggregateBind<FitBind>, FitDestroy);
                f.SetNullHandling(FunctionNullHandling::SPECIAL_HANDLING);
                set.AddFunction(f);
            }
        }
        loader.RegisterFunction(set);
    }
    // Categorical encoders on VARCHAR features.
    const auto string_features = LogicalType::LIST(V);
    fit_set.AddFunction(make_fit({V, string_features}, EncodeUpdate));
    fit_set.AddFunction(make_fit({V, string_features, V}, EncodeUpdate));
    // Text vectorizers: one VARCHAR document per row.
    fit_set.AddFunction(make_fit({V, V}, TextUpdate));
    fit_set.AddFunction(make_fit({V, V, V}, TextUpdate));
    loader.RegisterFunction(fit_set);

    AggregateFunctionSet validation_set("ml_fit_with_validation_agg");
    const auto B = LogicalType(LogicalTypeId::BOOLEAN), D = LogicalType(LogicalTypeId::DOUBLE);
    auto make_validation = [](vector<LogicalType> args, aggregate_update_t update) {
        AggregateFunction f("ml_fit_with_validation_agg", std::move(args), LogicalType(LogicalTypeId::BLOB),
                            AggregateFunction::StateSize<FitState>, compat::StateInit<FitInitialize>, update,
                            FitCombine, FitValidationFinalize, nullptr, compat::AggregateBind<FitBind>, FitDestroy);
        f.SetNullHandling(FunctionNullHandling::SPECIAL_HANDLING);
        return f;
    };
    validation_set.AddFunction(make_validation({V, D, features, B}, FitUpdate<true, false, false, false, true>));
    validation_set.AddFunction(make_validation({V, D, features, B, V}, FitUpdate<true, false, false, false, true>));
    validation_set.AddFunction(make_validation({V, D, features, B, V, D}, FitUpdate<true, true, false, false, true>));
    validation_set.AddFunction(make_validation({V, V, features, B}, FitUpdate<true, false, true, false, true>));
    validation_set.AddFunction(make_validation({V, V, features, B, V}, FitUpdate<true, false, true, false, true>));
    validation_set.AddFunction(make_validation({V, V, features, B, V, D}, FitUpdate<true, true, true, false, true>));
    loader.RegisterFunction(validation_set);

    AggregateFunctionSet offset_set("ml_fit_with_offset_agg");
    auto make_offset = [](vector<LogicalType> args, aggregate_update_t update) {
        AggregateFunction f("ml_fit_with_offset_agg", std::move(args), LogicalType(LogicalTypeId::BLOB),
                            AggregateFunction::StateSize<FitState>, compat::StateInit<FitInitialize>, update,
                            FitCombine, FitOffsetFinalize, nullptr, compat::AggregateBind<FitBind>, FitDestroy);
        f.SetNullHandling(FunctionNullHandling::SPECIAL_HANDLING);
        return f;
    };
    offset_set.AddFunction(make_offset({V, D, features, D}, FitUpdate<true, false, false, false, false, true>));
    offset_set.AddFunction(make_offset({V, D, features, D, V}, FitUpdate<true, false, false, false, false, true>));
    offset_set.AddFunction(make_offset({V, D, features, D, V, D}, FitUpdate<true, true, false, false, false, true>));
    loader.RegisterFunction(offset_set);

    AggregateFunctionSet group_set("ml_fit_with_group_agg");
    auto make_group = [](vector<LogicalType> args, aggregate_update_t update) {
        AggregateFunction f("ml_fit_with_group_agg", std::move(args), LogicalType(LogicalTypeId::BLOB),
                            AggregateFunction::StateSize<FitState>, compat::StateInit<FitInitialize>, update,
                            FitCombine, FitGroupFinalize, nullptr, compat::AggregateBind<FitBind>, FitDestroy);
        f.SetNullHandling(FunctionNullHandling::SPECIAL_HANDLING);
        return f;
    };
    group_set.AddFunction(make_group({V, D, features, D}, FitUpdate<true, false, false, false, false, true>));
    group_set.AddFunction(make_group({V, D, features, D, V}, FitUpdate<true, false, false, false, false, true>));
    group_set.AddFunction(make_group({V, D, features, D, V, D}, FitUpdate<true, true, false, false, false, true>));
    loader.RegisterFunction(group_set);

    AggregateFunctionSet features_set("ml_fit_with_features_agg");
    auto make_features = [](vector<LogicalType> args, aggregate_update_t update) {
        AggregateFunction f("ml_fit_with_features_agg", std::move(args), LogicalType(LogicalTypeId::BLOB),
                            AggregateFunction::StateSize<FitState>, compat::StateInit<FitInitialize>, update,
                            FitCombine, FitFeaturesFinalize, nullptr, compat::AggregateBind<FitBind>, FitDestroy);
        f.SetNullHandling(FunctionNullHandling::SPECIAL_HANDLING);
        return f;
    };
    const auto texts = LogicalType::LIST(V), embeddings = LogicalType::LIST(features);
    for (bool labels : {false, true}) {
        const auto y = labels ? V : D;
        auto plain = labels ? FitUpdate<true, false, true, false, false, false, true>
                            : FitUpdate<true, false, false, false, false, false, true>;
        auto weighted = labels ? FitUpdate<true, true, true, false, false, false, true>
                               : FitUpdate<true, true, false, false, false, false, true>;
        features_set.AddFunction(make_features({V, y, features, texts, embeddings}, plain));
        features_set.AddFunction(make_features({V, y, features, texts, embeddings, V}, plain));
        features_set.AddFunction(make_features({V, y, features, texts, embeddings, V, D}, weighted));
    }
    loader.RegisterFunction(features_set);

    using Overload = std::pair<vector<LogicalType>, aggregate_update_t>;
    auto make_rows = [&](const char *name, LogicalType result, aggregate_finalize_t finalize,
                         const vector<Overload> &overloads) {
        AggregateFunctionSet set(name);
        for (const auto &o : overloads) {
            AggregateFunction f(name, o.first, result, AggregateFunction::StateSize<FitState>,
                                compat::StateInit<FitInitialize>, o.second, FitCombine, finalize, nullptr,
                                compat::AggregateBind<FitBind>, FitDestroy);
            f.SetNullHandling(FunctionNullHandling::SPECIAL_HANDLING);
            set.AddFunction(f);
        }
        loader.RegisterFunction(set);
    };
    const vector<Overload> unsupervised {
        {{LogicalType(LogicalTypeId::VARCHAR), features}, FitUpdate<false>},
        {{LogicalType(LogicalTypeId::VARCHAR), features, LogicalType(LogicalTypeId::VARCHAR)}, FitUpdate<false>},
        {{LogicalType(LogicalTypeId::VARCHAR), features, LogicalType(LogicalTypeId::VARCHAR), LogicalType(LogicalTypeId::DOUBLE)}, FitUpdate<false, true>},
    };
    make_rows(kClusterAgg, LogicalType::LIST(LogicalType(LogicalTypeId::BIGINT)),
              RowsFinalize<kClusterAgg, kClusterMethods, int64_t>, unsupervised);
    make_rows(kOutlierAgg, LogicalType::LIST(LogicalType(LogicalTypeId::DOUBLE)),
              RowsFinalize<kOutlierAgg, kOutlierMethods, double>, unsupervised);
    auto fit_transform = unsupervised;
    fit_transform.push_back({{LogicalType(LogicalTypeId::VARCHAR), LogicalType(LogicalTypeId::DOUBLE), features}, FitUpdate<true>});
    fit_transform.push_back(
        {{LogicalType(LogicalTypeId::VARCHAR), LogicalType(LogicalTypeId::DOUBLE), features, LogicalType(LogicalTypeId::VARCHAR)}, FitUpdate<true>});
    fit_transform.push_back(
        {{LogicalType(LogicalTypeId::VARCHAR), LogicalType(LogicalTypeId::DOUBLE), features, LogicalType(LogicalTypeId::VARCHAR), LogicalType(LogicalTypeId::DOUBLE)},
         FitUpdate<true, true>});
    make_rows("ml_fit_transform_agg", LogicalType::LIST(LogicalType::LIST(LogicalType(LogicalTypeId::DOUBLE))),
              FitTransformFinalize, fit_transform);
}

} // namespace duckdb
