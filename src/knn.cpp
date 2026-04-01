#include <Rcpp.h>
#include <R_ext/BLAS.h>
#include <bigmemory/BigMatrix.h>
#include <bigmemory/MatrixAccessor.hpp>
#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <string>
#include <vector>

using namespace Rcpp;

namespace {

enum MetricCode {
  METRIC_EUCLIDEAN = 1,
  METRIC_SQEUCLIDEAN = 2,
  METRIC_COSINE = 3
};

inline MetricCode parse_metric_code(int metric_code) {
  switch (metric_code) {
  case METRIC_EUCLIDEAN:
    return METRIC_EUCLIDEAN;
  case METRIC_SQEUCLIDEAN:
    return METRIC_SQEUCLIDEAN;
  case METRIC_COSINE:
    return METRIC_COSINE;
  default:
    stop("Unsupported metric code");
  }
}

inline bool is_double_matrix_type(int matrix_type) {
  return matrix_type == 8;
}

inline bool is_float_matrix_type(int matrix_type) {
  return matrix_type == 6;
}

inline bool is_integer_matrix_type(int matrix_type) {
  return matrix_type == 4;
}

inline void stop_if_null(BigMatrix* ptr, const char* name) {
  if (ptr == nullptr) {
    stop("Null big.matrix pointer for `%s`", name);
  }
}

template <typename T>
class BigMatrixReader {
 public:
  explicit BigMatrixReader(BigMatrix* matrix)
    : nrow_(static_cast<std::size_t>(matrix->nrow())),
      ncol_(static_cast<std::size_t>(matrix->ncol())),
      separated_(matrix->separated_columns()) {
    if (separated_) {
      sep_accessor_.reset(new SepMatrixAccessor<T>(*matrix));
    } else {
      accessor_.reset(new MatrixAccessor<T>(*matrix));
    }
  }

  inline double value(std::size_t row, std::size_t col) const {
    if (separated_) {
      return static_cast<double>((*sep_accessor_)[col][row]);
    }
    return static_cast<double>((*accessor_)[col][row]);
  }

  inline std::size_t nrow() const {
    return nrow_;
  }

  inline std::size_t ncol() const {
    return ncol_;
  }

 private:
  std::size_t nrow_;
  std::size_t ncol_;
  bool separated_;
  std::unique_ptr<MatrixAccessor<T> > accessor_;
  std::unique_ptr<SepMatrixAccessor<T> > sep_accessor_;
};

template <typename T>
class BigMatrixWriter {
 public:
  explicit BigMatrixWriter(BigMatrix* matrix)
    : separated_(matrix->separated_columns()) {
    if (separated_) {
      sep_accessor_.reset(new SepMatrixAccessor<T>(*matrix));
    } else {
      accessor_.reset(new MatrixAccessor<T>(*matrix));
    }
  }

  inline void set(std::size_t row, std::size_t col, T value) {
    if (separated_) {
      (*sep_accessor_)[col][row] = value;
      return;
    }
    (*accessor_)[col][row] = value;
  }

 private:
  bool separated_;
  std::unique_ptr<MatrixAccessor<T> > accessor_;
  std::unique_ptr<SepMatrixAccessor<T> > sep_accessor_;
};

class ReferenceProvider {
 public:
  virtual ~ReferenceProvider() {}
  virtual std::size_t nrow() const = 0;
  virtual std::size_t ncol() const = 0;
  virtual std::vector<double> compute_row_sq_norms(bool validate_finite) const = 0;
  virtual void fill_block(std::size_t start,
                          std::size_t block_rows,
                          std::vector<double>& buffer) const = 0;
};

class QueryProvider {
 public:
  virtual ~QueryProvider() {}
  virtual std::size_t nrow() const = 0;
  virtual std::size_t ncol() const = 0;
  virtual bool same_source() const = 0;
  virtual void fill_block(std::size_t start,
                          std::size_t block_rows,
                          std::vector<double>& buffer,
                          std::vector<double>& sq_norms) const = 0;
};

template <typename Reader>
std::vector<double> compute_row_sq_norms_impl(const Reader& reader,
                                              const char* name,
                                              bool validate_finite) {
  std::vector<double> sq_norms(reader.nrow(), 0.0);
  for (std::size_t row = 0; row < reader.nrow(); ++row) {
    long double acc = 0.0L;
    for (std::size_t col = 0; col < reader.ncol(); ++col) {
      const double value = reader.value(row, col);
      if (validate_finite && !std::isfinite(value)) {
        stop("%s contains non-finite values", name);
      }
      acc += static_cast<long double>(value) * value;
    }
    sq_norms[row] = static_cast<double>(acc);
  }
  return sq_norms;
}

template <typename Reader>
void fill_block_impl(const Reader& reader,
                     std::size_t start,
                     std::size_t block_rows,
                     std::vector<double>& buffer,
                     std::vector<double>* sq_norms,
                     bool validate_finite,
                     const char* name) {
  const std::size_t ncol = reader.ncol();
  buffer.resize(block_rows * ncol);
  if (sq_norms != nullptr) {
    sq_norms->assign(block_rows, 0.0);
  }

  for (std::size_t col = 0; col < ncol; ++col) {
    for (std::size_t row = 0; row < block_rows; ++row) {
      const double value = reader.value(start + row, col);
      if (validate_finite && !std::isfinite(value)) {
        stop("%s contains non-finite values", name);
      }
      buffer[col * block_rows + row] = value;
      if (sq_norms != nullptr) {
        (*sq_norms)[row] += value * value;
      }
    }
  }
}

template <typename T>
class BigMatrixReferenceProvider : public ReferenceProvider {
 public:
  explicit BigMatrixReferenceProvider(BigMatrix* matrix)
    : reader_(matrix) {}

  std::size_t nrow() const {
    return reader_.nrow();
  }

  std::size_t ncol() const {
    return reader_.ncol();
  }

  std::vector<double> compute_row_sq_norms(bool validate_finite) const {
    return compute_row_sq_norms_impl(reader_, "Reference matrix", validate_finite);
  }

  void fill_block(std::size_t start,
                  std::size_t block_rows,
                  std::vector<double>& buffer) const {
    fill_block_impl(reader_, start, block_rows, buffer, nullptr, false, "Reference matrix");
  }

 private:
  BigMatrixReader<T> reader_;
};

template <typename T>
class BigMatrixQueryProvider : public QueryProvider {
 public:
  BigMatrixQueryProvider(BigMatrix* matrix, bool same_source)
    : reader_(matrix),
      same_source_(same_source) {}

  std::size_t nrow() const {
    return reader_.nrow();
  }

  std::size_t ncol() const {
    return reader_.ncol();
  }

  bool same_source() const {
    return same_source_;
  }

  void fill_block(std::size_t start,
                  std::size_t block_rows,
                  std::vector<double>& buffer,
                  std::vector<double>& sq_norms) const {
    fill_block_impl(reader_, start, block_rows, buffer, &sq_norms, true, "Query matrix");
  }

 private:
  BigMatrixReader<T> reader_;
  bool same_source_;
};

class DenseQueryProvider : public QueryProvider {
 public:
  explicit DenseQueryProvider(const NumericMatrix& query)
    : query_(query) {}

  std::size_t nrow() const {
    return static_cast<std::size_t>(query_.nrow());
  }

  std::size_t ncol() const {
    return static_cast<std::size_t>(query_.ncol());
  }

  bool same_source() const {
    return false;
  }

  void fill_block(std::size_t start,
                  std::size_t block_rows,
                  std::vector<double>& buffer,
                  std::vector<double>& sq_norms) const {
    const std::size_t ncol = this->ncol();
    buffer.resize(block_rows * ncol);
    sq_norms.assign(block_rows, 0.0);

    for (std::size_t col = 0; col < ncol; ++col) {
      for (std::size_t row = 0; row < block_rows; ++row) {
        const double value = query_(start + row, col);
        if (!std::isfinite(value)) {
          stop("Query matrix contains non-finite values");
        }
        buffer[col * block_rows + row] = value;
        sq_norms[row] += value * value;
      }
    }
  }

 private:
  NumericMatrix query_;
};

struct Match {
  std::size_t index;
  double comparable_distance;
};

inline bool match_less(const Match& lhs, const Match& rhs) {
  if (lhs.comparable_distance != rhs.comparable_distance) {
    return lhs.comparable_distance < rhs.comparable_distance;
  }
  return lhs.index < rhs.index;
}

std::vector<double> convert_sq_norms_to_cache(std::vector<double> sq_norms,
                                              MetricCode metric,
                                              const char* name,
                                              bool validate) {
  if (metric == METRIC_COSINE) {
    for (std::size_t i = 0; i < sq_norms.size(); ++i) {
      if (validate && (!std::isfinite(sq_norms[i]) || sq_norms[i] <= 0.0)) {
        stop("%s contains zero-norm or non-finite rows, which are not supported for cosine distance", name);
      }
      if (sq_norms[i] < 0.0) {
        sq_norms[i] = 0.0;
      }
      sq_norms[i] = std::sqrt(sq_norms[i]);
    }
  }
  return sq_norms;
}

void validate_cache_vector(const std::vector<double>& cache,
                           MetricCode metric,
                           const char* name) {
  for (std::size_t i = 0; i < cache.size(); ++i) {
    if (!std::isfinite(cache[i])) {
      stop("%s contains non-finite values", name);
    }
    if (metric == METRIC_COSINE) {
      if (cache[i] <= 0.0) {
        stop("%s contains zero-norm rows, which are not supported for cosine distance", name);
      }
    } else if (cache[i] < 0.0) {
      stop("%s contains negative values", name);
    }
  }
}

std::vector<double> materialize_reference_cache(const ReferenceProvider& reference,
                                                MetricCode metric,
                                                SEXP ref_cache) {
  if (!Rf_isNull(ref_cache)) {
    NumericVector cache(ref_cache);
    if (static_cast<std::size_t>(cache.size()) != reference.nrow()) {
      stop("Prepared reference cache has incompatible length");
    }
    std::vector<double> out(cache.begin(), cache.end());
    validate_cache_vector(out, metric, "Prepared reference cache");
    return out;
  }

  std::vector<double> out = convert_sq_norms_to_cache(
    reference.compute_row_sq_norms(true),
    metric,
    "Reference matrix",
    true
  );
  validate_cache_vector(out, metric, "Reference matrix");
  return out;
}

void convert_query_sq_norms(std::vector<double>& sq_norms, MetricCode metric) {
  if (metric == METRIC_COSINE) {
    for (std::size_t i = 0; i < sq_norms.size(); ++i) {
      if (sq_norms[i] <= 0.0) {
        stop("Cosine distance is undefined for zero-norm query rows");
      }
      sq_norms[i] = std::sqrt(sq_norms[i]);
    }
  } else {
    for (std::size_t i = 0; i < sq_norms.size(); ++i) {
      if (sq_norms[i] < 0.0) {
        sq_norms[i] = 0.0;
      }
    }
  }
}

inline double comparable_distance(MetricCode metric,
                                  double query_cache,
                                  double ref_cache,
                                  double dot) {
  if (metric == METRIC_COSINE) {
    const double denom = query_cache * ref_cache;
    if (denom <= 0.0) {
      stop("Cosine distance is undefined for zero-norm rows");
    }
    double similarity = dot / denom;
    if (similarity > 1.0) {
      similarity = 1.0;
    } else if (similarity < -1.0) {
      similarity = -1.0;
    }
    return 1.0 - similarity;
  }

  double distance_sq = query_cache + ref_cache - 2.0 * dot;
  if (distance_sq < 0.0) {
    distance_sq = 0.0;
  }
  return distance_sq;
}

inline double render_distance(MetricCode metric, double comparable) {
  if (metric == METRIC_EUCLIDEAN) {
    return std::sqrt(std::max(comparable, 0.0));
  }
  return comparable;
}

inline double comparable_radius(MetricCode metric, double radius) {
  if (!std::isfinite(radius) || radius < 0.0) {
    stop("`radius` must be a single non-negative finite number");
  }
  if (metric == METRIC_EUCLIDEAN) {
    return radius * radius;
  }
  return radius;
}

class IntegerCompatibleWriterBase {
 public:
  virtual ~IntegerCompatibleWriterBase() {}
  virtual void set(std::size_t row, std::size_t col, std::size_t value) = 0;
};

template <typename T>
class IntegerCompatibleWriter : public IntegerCompatibleWriterBase {
 public:
  explicit IntegerCompatibleWriter(BigMatrix* matrix)
    : writer_(matrix) {}

  void set(std::size_t row, std::size_t col, std::size_t value) {
    writer_.set(row, col, static_cast<T>(value));
  }

 private:
  BigMatrixWriter<T> writer_;
};

class DoubleWriter {
 public:
  explicit DoubleWriter(BigMatrix* matrix)
    : writer_(matrix) {}

  void set(std::size_t row, std::size_t col, double value) {
    writer_.set(row, col, value);
  }

 private:
  BigMatrixWriter<double> writer_;
};

std::unique_ptr<IntegerCompatibleWriterBase> make_integer_compatible_writer(BigMatrix* matrix,
                                                                            const char* name) {
  stop_if_null(matrix, name);
  const int matrix_type = matrix->matrix_type();
  if (is_integer_matrix_type(matrix_type)) {
    return std::unique_ptr<IntegerCompatibleWriterBase>(
      new IntegerCompatibleWriter<int>(matrix)
    );
  }
  if (is_double_matrix_type(matrix_type)) {
    return std::unique_ptr<IntegerCompatibleWriterBase>(
      new IntegerCompatibleWriter<double>(matrix)
    );
  }
  stop("%s big.matrix must store integers or doubles", name);
  return std::unique_ptr<IntegerCompatibleWriterBase>();
}

void validate_matrix_dimensions(BigMatrix* matrix,
                                std::size_t expected_rows,
                                std::size_t expected_cols,
                                const char* name) {
  stop_if_null(matrix, name);
  if (static_cast<std::size_t>(matrix->nrow()) != expected_rows ||
      static_cast<std::size_t>(matrix->ncol()) != expected_cols) {
    stop("%s has incompatible dimensions", name);
  }
}

void validate_knn_stream_destinations(BigMatrix* index_matrix,
                                      BigMatrix* distance_matrix,
                                      std::size_t n_query,
                                      int k) {
  validate_matrix_dimensions(index_matrix, n_query, static_cast<std::size_t>(k), "xpIndex");
  make_integer_compatible_writer(index_matrix, "xpIndex");
  if (distance_matrix != nullptr) {
    validate_matrix_dimensions(distance_matrix, n_query, static_cast<std::size_t>(k), "xpDistance");
    if (!is_double_matrix_type(distance_matrix->matrix_type())) {
      stop("`xpDistance` big.matrix must store doubles");
    }
  }
}

void validate_radius_stream_destinations(BigMatrix* index_matrix,
                                         BigMatrix* distance_matrix,
                                         BigMatrix* offset_matrix,
                                         std::size_t total_matches,
                                         std::size_t n_query) {
  validate_matrix_dimensions(index_matrix, total_matches, 1, "xpIndex");
  make_integer_compatible_writer(index_matrix, "xpIndex");

  if (distance_matrix != nullptr) {
    validate_matrix_dimensions(distance_matrix, total_matches, 1, "xpDistance");
    if (!is_double_matrix_type(distance_matrix->matrix_type())) {
      stop("`xpDistance` big.matrix must store doubles");
    }
  }

  validate_matrix_dimensions(offset_matrix, n_query + 1, 1, "xpOffset");
  make_integer_compatible_writer(offset_matrix, "xpOffset");
}

inline bool same_external_pointer(SEXP lhs, SEXP rhs) {
  if (TYPEOF(lhs) != EXTPTRSXP || TYPEOF(rhs) != EXTPTRSXP) {
    return false;
  }
  return R_ExternalPtrAddr(lhs) == R_ExternalPtrAddr(rhs);
}

std::unique_ptr<ReferenceProvider> make_reference_provider(SEXP xp_ref) {
  XPtr<BigMatrix> ref_ptr(xp_ref);
  stop_if_null(ref_ptr.get(), "x");
  const int matrix_type = ref_ptr->matrix_type();
  if (is_double_matrix_type(matrix_type)) {
    return std::unique_ptr<ReferenceProvider>(
      new BigMatrixReferenceProvider<double>(ref_ptr.get())
    );
  }
  if (is_float_matrix_type(matrix_type)) {
    return std::unique_ptr<ReferenceProvider>(
      new BigMatrixReferenceProvider<float>(ref_ptr.get())
    );
  }
  stop("Unsupported reference big.matrix type. Use a double- or float-based big.matrix.");
  return std::unique_ptr<ReferenceProvider>();
}

std::unique_ptr<QueryProvider> make_query_provider(SEXP xp_ref,
                                                   SEXP xp_query,
                                                   SEXP query_dense) {
  if (!Rf_isNull(query_dense)) {
    return std::unique_ptr<QueryProvider>(
      new DenseQueryProvider(as<NumericMatrix>(query_dense))
    );
  }

  SEXP source = Rf_isNull(xp_query) ? xp_ref : xp_query;
  const bool same_source = Rf_isNull(xp_query) || same_external_pointer(xp_ref, xp_query);
  XPtr<BigMatrix> query_ptr(source);
  stop_if_null(query_ptr.get(), "query");
  const int matrix_type = query_ptr->matrix_type();
  if (is_double_matrix_type(matrix_type)) {
    return std::unique_ptr<QueryProvider>(
      new BigMatrixQueryProvider<double>(query_ptr.get(), same_source)
    );
  }
  if (is_float_matrix_type(matrix_type)) {
    return std::unique_ptr<QueryProvider>(
      new BigMatrixQueryProvider<float>(query_ptr.get(), same_source)
    );
  }
  stop("Unsupported query big.matrix type. Use a double- or float-based big.matrix.");
  return std::unique_ptr<QueryProvider>();
}

inline bool candidate_is_better(double candidate_distance,
                                std::size_t candidate_index,
                                double current_distance,
                                std::size_t current_index) {
  return candidate_distance < current_distance ||
    (candidate_distance == current_distance && candidate_index < current_index);
}

inline bool candidate_is_worse(double candidate_distance,
                               std::size_t candidate_index,
                               double current_distance,
                               std::size_t current_index) {
  return candidate_distance > current_distance ||
    (candidate_distance == current_distance && candidate_index > current_index);
}

void update_topk(std::vector<double>& best_distances,
                 std::vector<std::size_t>& best_indices,
                 std::vector<std::size_t>& counts,
                 std::size_t query_offset,
                 int k,
                 std::size_t candidate_index,
                 double candidate_distance) {
  const std::size_t base = query_offset * static_cast<std::size_t>(k);
  if (counts[query_offset] < static_cast<std::size_t>(k)) {
    const std::size_t pos = base + counts[query_offset];
    best_distances[pos] = candidate_distance;
    best_indices[pos] = candidate_index;
    counts[query_offset] += 1;
    return;
  }

  std::size_t worst_pos = base;
  for (int slot = 1; slot < k; ++slot) {
    const std::size_t pos = base + static_cast<std::size_t>(slot);
    if (candidate_is_worse(best_distances[pos], best_indices[pos],
                           best_distances[worst_pos], best_indices[worst_pos])) {
      worst_pos = pos;
    }
  }

  if (candidate_is_better(candidate_distance, candidate_index,
                          best_distances[worst_pos], best_indices[worst_pos])) {
    best_distances[worst_pos] = candidate_distance;
    best_indices[worst_pos] = candidate_index;
  }
}

class ResultSink {
 public:
  explicit ResultSink(MetricCode metric)
    : metric_(metric) {}

  virtual ~ResultSink() {}
  virtual void write(std::size_t query_row,
                     const std::vector<std::size_t>& indices,
                     const std::vector<double>& comparable_distances) = 0;

 protected:
  double finalize(double comparable) const {
    return render_distance(metric_, comparable);
  }

 private:
  MetricCode metric_;
};

class InMemorySink : public ResultSink {
 public:
  InMemorySink(MetricCode metric, std::size_t n_query, int k)
    : ResultSink(metric),
      index_(static_cast<R_xlen_t>(n_query), k),
      distance_(static_cast<R_xlen_t>(n_query), k) {}

  void write(std::size_t query_row,
             const std::vector<std::size_t>& indices,
             const std::vector<double>& comparable_distances) {
    for (int col = 0; col < index_.ncol(); ++col) {
      index_(query_row, col) = static_cast<int>(indices[static_cast<std::size_t>(col)] + 1);
      distance_(query_row, col) = finalize(comparable_distances[static_cast<std::size_t>(col)]);
    }
  }

  List result(double n_ref, double n_query) const {
    return List::create(
      Named("index") = index_,
      Named("distance") = distance_,
      Named("n_ref") = n_ref,
      Named("n_query") = n_query
    );
  }

 private:
  IntegerMatrix index_;
  NumericMatrix distance_;
};

class StreamingSink : public ResultSink {
 public:
  StreamingSink(MetricCode metric, BigMatrix* index_matrix, BigMatrix* distance_matrix)
    : ResultSink(metric),
      index_writer_(make_integer_compatible_writer(index_matrix, "xpIndex")) {
    if (distance_matrix != nullptr) {
      distance_writer_.reset(new DoubleWriter(distance_matrix));
    }
  }

  void write(std::size_t query_row,
             const std::vector<std::size_t>& indices,
             const std::vector<double>& comparable_distances) {
    for (std::size_t col = 0; col < indices.size(); ++col) {
      index_writer_->set(query_row, col, indices[col] + 1);
      if (distance_writer_) {
        distance_writer_->set(query_row, col, finalize(comparable_distances[col]));
      }
    }
  }

 private:
  std::unique_ptr<IntegerCompatibleWriterBase> index_writer_;
  std::unique_ptr<DoubleWriter> distance_writer_;
};

void run_knn(const ReferenceProvider& reference,
             const QueryProvider& query,
             const std::vector<double>& ref_cache,
             MetricCode metric,
             int k,
             std::size_t block_size,
             bool exclude_self,
             bool progress,
             ResultSink& sink) {
  if (block_size == 0) {
    stop("`block_size` must be strictly positive");
  }

  const std::size_t n_ref = reference.nrow();
  const std::size_t n_query = query.nrow();
  const std::size_t n_col = reference.ncol();

  if (n_ref == 0 || n_col == 0) {
    stop("Reference big.matrix must have at least one row and one column");
  }
  if (n_query == 0) {
    stop("Query input must have at least one row");
  }
  if (query.ncol() != n_col) {
    stop("Reference and query inputs must have the same number of columns");
  }
  if (static_cast<std::size_t>(ref_cache.size()) != n_ref) {
    stop("Reference cache has incompatible length");
  }
  if (k < 1) {
    stop("`k` must be strictly positive");
  }

  const bool same_source = exclude_self && query.same_source();
  const std::size_t max_k = n_ref - (same_source ? 1 : 0);
  if (max_k == 0) {
    stop("No neighbours are available with `exclude_self = TRUE`");
  }
  if (static_cast<std::size_t>(k) > max_k) {
    stop("`k` exceeds the number of available neighbours");
  }

  const std::size_t query_block_size = std::max<std::size_t>(1, std::min(block_size, n_query));
  const std::size_t ref_block_size = std::max<std::size_t>(1, std::min(block_size, n_ref));

  std::vector<double> query_buffer;
  std::vector<double> query_cache;
  std::vector<double> ref_buffer;
  std::vector<double> crossprod;

  for (std::size_t query_start = 0; query_start < n_query; query_start += query_block_size) {
    checkUserInterrupt();

    const std::size_t query_rows = std::min(query_block_size, n_query - query_start);
    query.fill_block(query_start, query_rows, query_buffer, query_cache);
    convert_query_sq_norms(query_cache, metric);

    std::vector<double> best_distances(query_rows * static_cast<std::size_t>(k),
                                       std::numeric_limits<double>::infinity());
    std::vector<std::size_t> best_indices(query_rows * static_cast<std::size_t>(k),
                                          std::numeric_limits<std::size_t>::max());
    std::vector<std::size_t> counts(query_rows, 0);

    for (std::size_t ref_start = 0; ref_start < n_ref; ref_start += ref_block_size) {
      const std::size_t ref_rows = std::min(ref_block_size, n_ref - ref_start);
      reference.fill_block(ref_start, ref_rows, ref_buffer);
      crossprod.assign(ref_rows * query_rows, 0.0);

      const char trans_a = 'N';
      const char trans_b = 'T';
      const int m = static_cast<int>(ref_rows);
      const int n = static_cast<int>(query_rows);
      const int inner = static_cast<int>(n_col);
      const double alpha = 1.0;
      const double beta = 0.0;

      F77_CALL(dgemm)(&trans_a,
                      &trans_b,
                      &m,
                      &n,
                      &inner,
                      &alpha,
                      ref_buffer.data(),
                      &m,
                      query_buffer.data(),
                      &n,
                      &beta,
                      crossprod.data(),
                      &m FCONE FCONE);

      for (std::size_t query_offset = 0; query_offset < query_rows; ++query_offset) {
        const std::size_t global_query = query_start + query_offset;
        for (std::size_t ref_offset = 0; ref_offset < ref_rows; ++ref_offset) {
          const std::size_t global_ref = ref_start + ref_offset;
          if (same_source && global_ref == global_query) {
            continue;
          }
          const double distance = comparable_distance(
            metric,
            query_cache[query_offset],
            ref_cache[global_ref],
            crossprod[ref_offset + ref_rows * query_offset]
          );
          update_topk(best_distances,
                      best_indices,
                      counts,
                      query_offset,
                      k,
                      global_ref,
                      distance);
        }
      }
    }

    std::vector<std::size_t> row_indices(static_cast<std::size_t>(k));
    std::vector<double> row_distances(static_cast<std::size_t>(k));

    for (std::size_t query_offset = 0; query_offset < query_rows; ++query_offset) {
      if (counts[query_offset] != static_cast<std::size_t>(k)) {
        stop("Internal error while collecting nearest neighbours");
      }

      const std::size_t base = query_offset * static_cast<std::size_t>(k);
      std::vector<int> order(static_cast<std::size_t>(k));
      for (int slot = 0; slot < k; ++slot) {
        order[static_cast<std::size_t>(slot)] = slot;
      }
      std::sort(order.begin(), order.end(),
                [&](int lhs, int rhs) {
                  const std::size_t left = base + static_cast<std::size_t>(lhs);
                  const std::size_t right = base + static_cast<std::size_t>(rhs);
                  if (best_distances[left] != best_distances[right]) {
                    return best_distances[left] < best_distances[right];
                  }
                  return best_indices[left] < best_indices[right];
                });

      for (int slot = 0; slot < k; ++slot) {
        const std::size_t pos = base + static_cast<std::size_t>(order[static_cast<std::size_t>(slot)]);
        row_indices[static_cast<std::size_t>(slot)] = best_indices[pos];
        row_distances[static_cast<std::size_t>(slot)] = best_distances[pos];
      }

      sink.write(query_start + query_offset, row_indices, row_distances);
    }

    if (progress) {
      Rcout << "\rProcessed " << (query_start + query_rows) << " / " << n_query << " query rows";
      if (query_start + query_rows == n_query) {
        Rcout << std::endl;
      }
    }
  }
}

std::vector<int> run_radius_count(const ReferenceProvider& reference,
                                  const QueryProvider& query,
                                  const std::vector<double>& ref_cache,
                                  MetricCode metric,
                                  double radius,
                                  std::size_t block_size,
                                  bool exclude_self,
                                  bool progress) {
  const std::size_t n_ref = reference.nrow();
  const std::size_t n_query = query.nrow();
  const std::size_t n_col = reference.ncol();

  if (n_ref == 0 || n_col == 0) {
    stop("Reference big.matrix must have at least one row and one column");
  }
  if (n_query == 0) {
    stop("Query input must have at least one row");
  }
  if (query.ncol() != n_col) {
    stop("Reference and query inputs must have the same number of columns");
  }
  if (static_cast<std::size_t>(ref_cache.size()) != n_ref) {
    stop("Reference cache has incompatible length");
  }

  const bool same_source = exclude_self && query.same_source();
  const double threshold = comparable_radius(metric, radius);
  const std::size_t query_block_size = std::max<std::size_t>(1, std::min(block_size, n_query));
  const std::size_t ref_block_size = std::max<std::size_t>(1, std::min(block_size, n_ref));

  std::vector<int> counts(n_query, 0);
  std::vector<double> query_buffer;
  std::vector<double> query_cache;
  std::vector<double> ref_buffer;
  std::vector<double> crossprod;

  for (std::size_t query_start = 0; query_start < n_query; query_start += query_block_size) {
    checkUserInterrupt();

    const std::size_t query_rows = std::min(query_block_size, n_query - query_start);
    query.fill_block(query_start, query_rows, query_buffer, query_cache);
    convert_query_sq_norms(query_cache, metric);

    for (std::size_t ref_start = 0; ref_start < n_ref; ref_start += ref_block_size) {
      const std::size_t ref_rows = std::min(ref_block_size, n_ref - ref_start);
      reference.fill_block(ref_start, ref_rows, ref_buffer);
      crossprod.assign(ref_rows * query_rows, 0.0);

      const char trans_a = 'N';
      const char trans_b = 'T';
      const int m = static_cast<int>(ref_rows);
      const int n = static_cast<int>(query_rows);
      const int inner = static_cast<int>(n_col);
      const double alpha = 1.0;
      const double beta = 0.0;

      F77_CALL(dgemm)(&trans_a,
                      &trans_b,
                      &m,
                      &n,
                      &inner,
                      &alpha,
                      ref_buffer.data(),
                      &m,
                      query_buffer.data(),
                      &n,
                      &beta,
                      crossprod.data(),
                      &m FCONE FCONE);

      for (std::size_t query_offset = 0; query_offset < query_rows; ++query_offset) {
        const std::size_t global_query = query_start + query_offset;
        for (std::size_t ref_offset = 0; ref_offset < ref_rows; ++ref_offset) {
          const std::size_t global_ref = ref_start + ref_offset;
          if (same_source && global_ref == global_query) {
            continue;
          }
          const double distance = comparable_distance(
            metric,
            query_cache[query_offset],
            ref_cache[global_ref],
            crossprod[ref_offset + ref_rows * query_offset]
          );
          if (distance <= threshold) {
            counts[global_query] += 1;
          }
        }
      }
    }

    if (progress) {
      Rcout << "\rProcessed " << (query_start + query_rows) << " / " << n_query << " query rows";
      if (query_start + query_rows == n_query) {
        Rcout << std::endl;
      }
    }
  }

  return counts;
}

NumericVector counts_to_offsets(const std::vector<int>& counts) {
  NumericVector offsets(static_cast<R_xlen_t>(counts.size() + 1), 1.0);
  double cursor = 1.0;
  for (std::size_t i = 0; i < counts.size(); ++i) {
    offsets[static_cast<R_xlen_t>(i)] = cursor;
    cursor += static_cast<double>(counts[i]);
  }
  offsets[static_cast<R_xlen_t>(counts.size())] = cursor;
  return offsets;
}

List run_radius_collect_inmemory(const ReferenceProvider& reference,
                                 const QueryProvider& query,
                                 const std::vector<double>& ref_cache,
                                 MetricCode metric,
                                 double radius,
                                 std::size_t block_size,
                                 bool exclude_self,
                                 bool sort_results,
                                 bool progress,
                                 const std::vector<int>& counts) {
  const std::size_t n_ref = reference.nrow();
  const std::size_t n_query = query.nrow();
  const std::size_t n_col = reference.ncol();
  const bool same_source = exclude_self && query.same_source();
  const double threshold = comparable_radius(metric, radius);
  const NumericVector offsets = counts_to_offsets(counts);
  const std::size_t total_matches = static_cast<std::size_t>(offsets[offsets.size() - 1] - 1.0);

  IntegerVector index(static_cast<R_xlen_t>(total_matches));
  NumericVector distance(static_cast<R_xlen_t>(total_matches));

  const std::size_t query_block_size = std::max<std::size_t>(1, std::min(block_size, n_query));
  const std::size_t ref_block_size = std::max<std::size_t>(1, std::min(block_size, n_ref));

  std::vector<double> query_buffer;
  std::vector<double> query_cache;
  std::vector<double> ref_buffer;
  std::vector<double> crossprod;

  for (std::size_t query_start = 0; query_start < n_query; query_start += query_block_size) {
    checkUserInterrupt();

    const std::size_t query_rows = std::min(query_block_size, n_query - query_start);
    query.fill_block(query_start, query_rows, query_buffer, query_cache);
    convert_query_sq_norms(query_cache, metric);

    std::vector< std::vector<Match> > matches(query_rows);
    for (std::size_t row = 0; row < query_rows; ++row) {
      matches[row].reserve(static_cast<std::size_t>(counts[query_start + row]));
    }

    for (std::size_t ref_start = 0; ref_start < n_ref; ref_start += ref_block_size) {
      const std::size_t ref_rows = std::min(ref_block_size, n_ref - ref_start);
      reference.fill_block(ref_start, ref_rows, ref_buffer);
      crossprod.assign(ref_rows * query_rows, 0.0);

      const char trans_a = 'N';
      const char trans_b = 'T';
      const int m = static_cast<int>(ref_rows);
      const int n = static_cast<int>(query_rows);
      const int inner = static_cast<int>(n_col);
      const double alpha = 1.0;
      const double beta = 0.0;

      F77_CALL(dgemm)(&trans_a,
                      &trans_b,
                      &m,
                      &n,
                      &inner,
                      &alpha,
                      ref_buffer.data(),
                      &m,
                      query_buffer.data(),
                      &n,
                      &beta,
                      crossprod.data(),
                      &m FCONE FCONE);

      for (std::size_t query_offset = 0; query_offset < query_rows; ++query_offset) {
        const std::size_t global_query = query_start + query_offset;
        for (std::size_t ref_offset = 0; ref_offset < ref_rows; ++ref_offset) {
          const std::size_t global_ref = ref_start + ref_offset;
          if (same_source && global_ref == global_query) {
            continue;
          }
          const double comp = comparable_distance(
            metric,
            query_cache[query_offset],
            ref_cache[global_ref],
            crossprod[ref_offset + ref_rows * query_offset]
          );
          if (comp <= threshold) {
            matches[query_offset].push_back(Match{global_ref, comp});
          }
        }
      }
    }

    for (std::size_t query_offset = 0; query_offset < query_rows; ++query_offset) {
      if (sort_results) {
        std::sort(matches[query_offset].begin(), matches[query_offset].end(), match_less);
      }
      std::size_t write_pos = static_cast<std::size_t>(offsets[query_start + query_offset] - 1.0);
      for (std::size_t j = 0; j < matches[query_offset].size(); ++j) {
        index[static_cast<R_xlen_t>(write_pos)] = static_cast<int>(matches[query_offset][j].index + 1);
        distance[static_cast<R_xlen_t>(write_pos)] = render_distance(metric, matches[query_offset][j].comparable_distance);
        write_pos += 1;
      }
    }

    if (progress) {
      Rcout << "\rProcessed " << (query_start + query_rows) << " / " << n_query << " query rows";
      if (query_start + query_rows == n_query) {
        Rcout << std::endl;
      }
    }
  }

  return List::create(
    Named("index") = index,
    Named("distance") = distance,
    Named("offset") = offsets,
    Named("n_match") = wrap(counts),
    Named("n_ref") = static_cast<double>(n_ref),
    Named("n_query") = static_cast<double>(n_query)
  );
}

List run_radius_collect_stream(const ReferenceProvider& reference,
                               const QueryProvider& query,
                               const std::vector<double>& ref_cache,
                               MetricCode metric,
                               double radius,
                               std::size_t block_size,
                               bool exclude_self,
                               bool sort_results,
                               bool progress,
                               const std::vector<int>& counts,
                               BigMatrix* index_matrix,
                               BigMatrix* distance_matrix,
                               BigMatrix* offset_matrix) {
  const std::size_t n_ref = reference.nrow();
  const std::size_t n_query = query.nrow();
  const std::size_t n_col = reference.ncol();
  const bool same_source = exclude_self && query.same_source();
  const double threshold = comparable_radius(metric, radius);
  const NumericVector offsets = counts_to_offsets(counts);
  const std::size_t total_matches = static_cast<std::size_t>(offsets[offsets.size() - 1] - 1.0);

  validate_radius_stream_destinations(index_matrix, distance_matrix, offset_matrix, total_matches, n_query);

  std::unique_ptr<IntegerCompatibleWriterBase> index_writer =
    make_integer_compatible_writer(index_matrix, "xpIndex");
  std::unique_ptr<IntegerCompatibleWriterBase> offset_writer =
    make_integer_compatible_writer(offset_matrix, "xpOffset");
  std::unique_ptr<DoubleWriter> distance_writer;
  if (distance_matrix != nullptr) {
    distance_writer.reset(new DoubleWriter(distance_matrix));
  }

  for (R_xlen_t i = 0; i < offsets.size(); ++i) {
    offset_writer->set(static_cast<std::size_t>(i), 0, static_cast<std::size_t>(offsets[i]));
  }

  const std::size_t query_block_size = std::max<std::size_t>(1, std::min(block_size, n_query));
  const std::size_t ref_block_size = std::max<std::size_t>(1, std::min(block_size, n_ref));

  std::vector<double> query_buffer;
  std::vector<double> query_cache;
  std::vector<double> ref_buffer;
  std::vector<double> crossprod;

  for (std::size_t query_start = 0; query_start < n_query; query_start += query_block_size) {
    checkUserInterrupt();

    const std::size_t query_rows = std::min(query_block_size, n_query - query_start);
    query.fill_block(query_start, query_rows, query_buffer, query_cache);
    convert_query_sq_norms(query_cache, metric);

    std::vector< std::vector<Match> > matches(query_rows);
    for (std::size_t row = 0; row < query_rows; ++row) {
      matches[row].reserve(static_cast<std::size_t>(counts[query_start + row]));
    }

    for (std::size_t ref_start = 0; ref_start < n_ref; ref_start += ref_block_size) {
      const std::size_t ref_rows = std::min(ref_block_size, n_ref - ref_start);
      reference.fill_block(ref_start, ref_rows, ref_buffer);
      crossprod.assign(ref_rows * query_rows, 0.0);

      const char trans_a = 'N';
      const char trans_b = 'T';
      const int m = static_cast<int>(ref_rows);
      const int n = static_cast<int>(query_rows);
      const int inner = static_cast<int>(n_col);
      const double alpha = 1.0;
      const double beta = 0.0;

      F77_CALL(dgemm)(&trans_a,
                      &trans_b,
                      &m,
                      &n,
                      &inner,
                      &alpha,
                      ref_buffer.data(),
                      &m,
                      query_buffer.data(),
                      &n,
                      &beta,
                      crossprod.data(),
                      &m FCONE FCONE);

      for (std::size_t query_offset = 0; query_offset < query_rows; ++query_offset) {
        const std::size_t global_query = query_start + query_offset;
        for (std::size_t ref_offset = 0; ref_offset < ref_rows; ++ref_offset) {
          const std::size_t global_ref = ref_start + ref_offset;
          if (same_source && global_ref == global_query) {
            continue;
          }
          const double comp = comparable_distance(
            metric,
            query_cache[query_offset],
            ref_cache[global_ref],
            crossprod[ref_offset + ref_rows * query_offset]
          );
          if (comp <= threshold) {
            matches[query_offset].push_back(Match{global_ref, comp});
          }
        }
      }
    }

    for (std::size_t query_offset = 0; query_offset < query_rows; ++query_offset) {
      if (sort_results) {
        std::sort(matches[query_offset].begin(), matches[query_offset].end(), match_less);
      }
      std::size_t write_pos = static_cast<std::size_t>(offsets[query_start + query_offset] - 1.0);
      for (std::size_t j = 0; j < matches[query_offset].size(); ++j) {
        index_writer->set(write_pos, 0, matches[query_offset][j].index + 1);
        if (distance_writer) {
          distance_writer->set(write_pos, 0, render_distance(metric, matches[query_offset][j].comparable_distance));
        }
        write_pos += 1;
      }
    }

    if (progress) {
      Rcout << "\rProcessed " << (query_start + query_rows) << " / " << n_query << " query rows";
      if (query_start + query_rows == n_query) {
        Rcout << std::endl;
      }
    }
  }

  return List::create(
    Named("n_match") = wrap(counts),
    Named("n_ref") = static_cast<double>(n_ref),
    Named("n_query") = static_cast<double>(n_query)
  );
}

} // namespace

// [[Rcpp::export(name = ".knn_prepare_bigmatrix_impl")]]
SEXP knn_prepare_bigmatrix_impl(SEXP xp_ref,
                                int metric_code = 1,
                                bool validate = true) {
  MetricCode metric = parse_metric_code(metric_code);
  std::unique_ptr<ReferenceProvider> reference = make_reference_provider(xp_ref);
  if (reference->nrow() == 0 || reference->ncol() == 0) {
    stop("Reference big.matrix must have at least one row and one column");
  }

  std::vector<double> cache = convert_sq_norms_to_cache(
    reference->compute_row_sq_norms(validate),
    metric,
    "Reference matrix",
    validate
  );

  return List::create(
    Named("row_cache") = wrap(cache),
    Named("n_ref") = static_cast<double>(reference->nrow()),
    Named("n_col") = static_cast<double>(reference->ncol())
  );
}

// [[Rcpp::export(name = ".knn_bigmatrix_impl")]]
SEXP knn_bigmatrix_impl(SEXP xp_ref,
                        SEXP ref_cache = R_NilValue,
                        int metric_code = 1,
                        SEXP xp_query = R_NilValue,
                        SEXP query_dense = R_NilValue,
                        int k = 10,
                        std::size_t block_size = 1024,
                        bool exclude_self = true,
                        bool progress = false) {
  MetricCode metric = parse_metric_code(metric_code);
  std::unique_ptr<ReferenceProvider> reference = make_reference_provider(xp_ref);
  std::unique_ptr<QueryProvider> query = make_query_provider(xp_ref, xp_query, query_dense);
  std::vector<double> cache = materialize_reference_cache(*reference, metric, ref_cache);

  if (reference->nrow() > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
      query->nrow() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    stop("In-memory output requires `n_ref` and `n_query` to fit in R integer dimensions");
  }

  InMemorySink sink(metric, query->nrow(), k);
  run_knn(*reference, *query, cache, metric, k, block_size, exclude_self, progress, sink);
  return sink.result(static_cast<double>(reference->nrow()),
                     static_cast<double>(query->nrow()));
}

// [[Rcpp::export(name = ".knn_stream_bigmatrix_impl")]]
SEXP knn_stream_bigmatrix_impl(SEXP xp_ref,
                               SEXP ref_cache = R_NilValue,
                               int metric_code = 1,
                               SEXP xp_query = R_NilValue,
                               SEXP query_dense = R_NilValue,
                               SEXP xp_index = R_NilValue,
                               SEXP xp_distance = R_NilValue,
                               int k = 10,
                               std::size_t block_size = 1024,
                               bool exclude_self = true,
                               bool progress = false) {
  MetricCode metric = parse_metric_code(metric_code);
  std::unique_ptr<ReferenceProvider> reference = make_reference_provider(xp_ref);
  std::unique_ptr<QueryProvider> query = make_query_provider(xp_ref, xp_query, query_dense);
  std::vector<double> cache = materialize_reference_cache(*reference, metric, ref_cache);

  XPtr<BigMatrix> index_matrix(xp_index);
  BigMatrix* index_ptr = index_matrix.get();
  BigMatrix* distance_ptr = nullptr;
  if (!Rf_isNull(xp_distance)) {
    XPtr<BigMatrix> distance_matrix(xp_distance);
    distance_ptr = distance_matrix.get();
  }

  validate_knn_stream_destinations(index_ptr, distance_ptr, query->nrow(), k);

  StreamingSink sink(metric, index_ptr, distance_ptr);
  run_knn(*reference, *query, cache, metric, k, block_size, exclude_self, progress, sink);

  return List::create(
    Named("n_ref") = static_cast<double>(reference->nrow()),
    Named("n_query") = static_cast<double>(query->nrow())
  );
}

// [[Rcpp::export(name = ".count_within_radius_impl")]]
SEXP count_within_radius_impl(SEXP xp_ref,
                              SEXP ref_cache = R_NilValue,
                              int metric_code = 1,
                              SEXP xp_query = R_NilValue,
                              SEXP query_dense = R_NilValue,
                              double radius = 0.0,
                              std::size_t block_size = 1024,
                              bool exclude_self = true,
                              bool progress = false) {
  MetricCode metric = parse_metric_code(metric_code);
  std::unique_ptr<ReferenceProvider> reference = make_reference_provider(xp_ref);
  std::unique_ptr<QueryProvider> query = make_query_provider(xp_ref, xp_query, query_dense);
  std::vector<double> cache = materialize_reference_cache(*reference, metric, ref_cache);

  return wrap(run_radius_count(*reference, *query, cache, metric, radius, block_size, exclude_self, progress));
}

// [[Rcpp::export(name = ".radius_bigmatrix_impl")]]
SEXP radius_bigmatrix_impl(SEXP xp_ref,
                           SEXP ref_cache = R_NilValue,
                           int metric_code = 1,
                           SEXP xp_query = R_NilValue,
                           SEXP query_dense = R_NilValue,
                           double radius = 0.0,
                           std::size_t block_size = 1024,
                           bool exclude_self = true,
                           bool sort = true,
                           bool progress = false) {
  MetricCode metric = parse_metric_code(metric_code);
  std::unique_ptr<ReferenceProvider> reference = make_reference_provider(xp_ref);
  std::unique_ptr<QueryProvider> query = make_query_provider(xp_ref, xp_query, query_dense);
  std::vector<double> cache = materialize_reference_cache(*reference, metric, ref_cache);
  std::vector<int> counts = run_radius_count(*reference, *query, cache, metric, radius, block_size, exclude_self, false);

  return run_radius_collect_inmemory(*reference, *query, cache, metric, radius, block_size, exclude_self, sort, progress, counts);
}

// [[Rcpp::export(name = ".radius_stream_bigmatrix_impl")]]
SEXP radius_stream_bigmatrix_impl(SEXP xp_ref,
                                  SEXP ref_cache = R_NilValue,
                                  int metric_code = 1,
                                  SEXP xp_query = R_NilValue,
                                  SEXP query_dense = R_NilValue,
                                  SEXP xp_index = R_NilValue,
                                  SEXP xp_distance = R_NilValue,
                                  SEXP xp_offset = R_NilValue,
                                  double radius = 0.0,
                                  std::size_t block_size = 1024,
                                  bool exclude_self = true,
                                  bool sort = true,
                                  bool progress = false) {
  MetricCode metric = parse_metric_code(metric_code);
  std::unique_ptr<ReferenceProvider> reference = make_reference_provider(xp_ref);
  std::unique_ptr<QueryProvider> query = make_query_provider(xp_ref, xp_query, query_dense);
  std::vector<double> cache = materialize_reference_cache(*reference, metric, ref_cache);
  std::vector<int> counts = run_radius_count(*reference, *query, cache, metric, radius, block_size, exclude_self, false);

  XPtr<BigMatrix> index_matrix(xp_index);
  BigMatrix* index_ptr = index_matrix.get();
  BigMatrix* distance_ptr = nullptr;
  if (!Rf_isNull(xp_distance)) {
    XPtr<BigMatrix> distance_matrix(xp_distance);
    distance_ptr = distance_matrix.get();
  }
  XPtr<BigMatrix> offset_matrix(xp_offset);
  BigMatrix* offset_ptr = offset_matrix.get();

  return run_radius_collect_stream(*reference,
                                   *query,
                                   cache,
                                   metric,
                                   radius,
                                   block_size,
                                   exclude_self,
                                   sort,
                                   progress,
                                   counts,
                                   index_ptr,
                                   distance_ptr,
                                   offset_ptr);
}
