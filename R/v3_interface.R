normalize_progress_flag <- function(progress) {
    if (!is.logical(progress) || length(progress) != 1L || is.na(progress)) {
        stop("`progress` must be TRUE or FALSE", call. = FALSE)
    }
    progress
}

normalize_num_threads <- function(num_threads) {
    if (!is.numeric(num_threads) || length(num_threads) != 1L || is.na(num_threads) || num_threads < 1) {
        stop("`num_threads` must be a single positive integer", call. = FALSE)
    }
    as.integer(num_threads)
}

normalize_cache_path <- function(cache_path, arg = "cache_path") {
    if (!is.character(cache_path) || length(cache_path) != 1L || is.na(cache_path) || !nzchar(cache_path)) {
        stop(sprintf("`%s` must be a single non-empty path", arg), call. = FALSE)
    }
    cache_path
}

parse_memory_budget <- function(memory_budget) {
    if (is.numeric(memory_budget)) {
        if (length(memory_budget) != 1L || is.na(memory_budget) || !is.finite(memory_budget) || memory_budget <= 0) {
            stop("`memory_budget` must be a single positive number of bytes or a size string such as \"2GB\"", call. = FALSE)
        }
        return(as.numeric(memory_budget))
    }

    if (!is.character(memory_budget) || length(memory_budget) != 1L || is.na(memory_budget)) {
        stop("`memory_budget` must be a single positive number of bytes or a size string such as \"2GB\"", call. = FALSE)
    }

    match <- regexec("^\\s*([0-9]+(?:\\.[0-9]+)?)\\s*([kmgtp]?i?b?)?\\s*$", tolower(memory_budget))
    parts <- regmatches(tolower(memory_budget), match)[[1L]]
    if (length(parts) == 0L) {
        stop("`memory_budget` must be a single positive number of bytes or a size string such as \"2GB\"", call. = FALSE)
    }

    unit <- if (length(parts) < 3L || is.na(parts[3L]) || !nzchar(parts[3L])) "b" else parts[3L]
    scales <- c(
        b = 1,
        k = 1e3,
        kb = 1e3,
        m = 1e6,
        mb = 1e6,
        g = 1e9,
        gb = 1e9,
        t = 1e12,
        tb = 1e12,
        p = 1e15,
        pb = 1e15,
        ki = 1024,
        kib = 1024,
        mi = 1024^2,
        mib = 1024^2,
        gi = 1024^3,
        gib = 1024^3,
        ti = 1024^4,
        tib = 1024^4,
        pi = 1024^5,
        pib = 1024^5
    )
    scale <- unname(scales[unit])
    if (length(scale) == 0L || is.na(scale)) {
        stop("Unsupported `memory_budget` unit", call. = FALSE)
    }
    as.numeric(parts[2L]) * scale
}

format_memory_budget <- function(bytes) {
    units <- c("B", "KB", "MB", "GB", "TB", "PB")
    value <- as.numeric(bytes)
    unit <- units[1L]
    for (next_unit in units[-1L]) {
        if (value < 1000) {
            break
        }
        value <- value / 1000
        unit <- next_unit
    }
    sprintf("%.3g%s", value, unit)
}

estimate_block_size <- function(n_col, memory_budget_bytes, n_ref = Inf, n_query = Inf) {
    n_col <- as.numeric(n_col)
    usable_doubles <- max(16, floor((memory_budget_bytes / 8) / 1.25))
    linear_term <- 2 * n_col + 8
    discriminant <- linear_term^2 + 4 * usable_doubles
    block_size <- floor((-linear_term + sqrt(discriminant)) / 2)
    block_size <- max(1L, as.integer(block_size))
    block_size <- min(block_size, as.integer(max(1, min(n_ref, n_query))))
    as.integer(block_size)
}

reference_shape <- function(x) {
    if (inherits(x, "bigknn_prepared")) {
        ref <- validate_prepared_reference(x)
        return(list(
            n_ref = as.integer(ref$n_ref),
            n_col = as.integer(ref$n_col),
            metric = ref$metric
        ))
    }

    if (methods::is(x, "big.matrix")) {
        return(list(
            n_ref = as.integer(nrow(x)),
            n_col = as.integer(ncol(x)),
            metric = NULL
        ))
    }

    if (identical(typeof(x), "externalptr")) {
        meta <- .knn_prepare_bigmatrix_impl(
            xp_ref = x,
            metric_code = 1L,
            validate = FALSE
        )
        return(list(
            n_ref = as.integer(meta$n_ref),
            n_col = as.integer(meta$n_col),
            metric = NULL
        ))
    }

    stop("`x` must be a `bigmemory::big.matrix`, external pointer, or prepared reference", call. = FALSE)
}

new_knn_plan <- function(metric,
                         memory_budget_bytes,
                         block_size,
                         num_threads,
                         progress,
                         n_ref,
                         n_col) {
    structure(
        list(
            metric = metric,
            memory_budget = format_memory_budget(memory_budget_bytes),
            memory_budget_bytes = as.numeric(memory_budget_bytes),
            block_size = as.integer(block_size),
            num_threads = as.integer(num_threads),
            progress = progress,
            n_ref = as.integer(n_ref),
            n_col = as.integer(n_col),
            exact = TRUE,
            backend = "bruteforce"
        ),
        class = "bigknn_plan"
    )
}

validate_knn_plan <- function(plan) {
    if (!inherits(plan, "bigknn_plan")) {
        stop("`plan` must be a `knn_plan_bigmatrix()` result", call. = FALSE)
    }
    plan$metric <- normalize_metric(plan$metric)
    plan$block_size <- normalize_block_size(plan$block_size)
    plan$num_threads <- normalize_num_threads(plan$num_threads)
    plan$progress <- normalize_progress_flag(plan$progress)
    plan
}

resolve_plan_metric <- function(metric, metric_missing, plan = NULL) {
    if (is.null(plan)) {
        return(normalize_metric(metric))
    }
    plan <- validate_knn_plan(plan)
    if (metric_missing) {
        return(plan$metric)
    }
    metric <- normalize_metric(metric)
    if (!identical(metric, plan$metric)) {
        stop("`metric` does not match `plan$metric`", call. = FALSE)
    }
    metric
}

resolve_block_size_with_plan <- function(block_size, plan = NULL) {
    if (!is.null(plan)) {
        return(validate_knn_plan(plan)$block_size)
    }
    normalize_block_size(block_size)
}

with_plan_execution <- function(plan, expr) {
    expr <- substitute(expr)
    if (is.null(plan)) {
        return(eval(expr, envir = parent.frame()))
    }

    plan <- validate_knn_plan(plan)
    env_names <- c(
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "BLIS_NUM_THREADS"
    )
    old <- Sys.getenv(env_names, unset = NA_character_)
    on.exit({
        to_unset <- names(old)[is.na(old)]
        if (length(to_unset) > 0L) {
            Sys.unsetenv(to_unset)
        }
        to_restore <- old[!is.na(old)]
        if (length(to_restore) > 0L) {
            do.call(Sys.setenv, as.list(to_restore))
        }
    }, add = TRUE)

    values <- rep.int(as.character(plan$num_threads), length(env_names))
    names(values) <- env_names
    do.call(Sys.setenv, as.list(values))
    eval(expr, envir = parent.frame())
}

maybe_describe_bigmatrix <- function(x) {
    if (methods::is(x, "big.matrix")) {
        if (!requireNamespace("bigmemory", quietly = TRUE)) {
            stop("`bigmemory` must be installed to serialize prepared references", call. = FALSE)
        }
        return(bigmemory::describe(x))
    }
    if (inherits(x, "bigknn_prepared")) {
        return(x$source_descriptor %||% NULL)
    }
    NULL
}

attach_bigmatrix_descriptor <- function(descriptor, arg = "descriptor") {
    if (is.null(descriptor)) {
        stop(sprintf("`%s` is required to reattach the big.matrix", arg), call. = FALSE)
    }
    if (!requireNamespace("bigmemory", quietly = TRUE)) {
        stop("`bigmemory` must be installed to attach persisted descriptors", call. = FALSE)
    }
    bigmemory::attach.big.matrix(descriptor)
}

serialize_prepared_reference <- function(ref) {
    ref <- validate_prepared_reference(ref)
    list(
        metric = ref$metric,
        row_cache = as.numeric(ref$row_cache),
        block_size = as.integer(ref$block_size),
        n_ref = as.integer(ref$n_ref),
        n_col = as.integer(ref$n_col),
        validated = isTRUE(ref$validated),
        source_descriptor = ref$source_descriptor %||% NULL,
        cache_path = ref$cache_path %||% NULL,
        plan = ref$plan %||% NULL
    )
}

restore_prepared_reference <- function(spec) {
    source <- attach_bigmatrix_descriptor(spec$source_descriptor, "source_descriptor")
    new_prepared_result(
        xp_ref = methods::slot(source, "address"),
        row_cache = spec$row_cache,
        metric = spec$metric,
        block_size = spec$block_size,
        n_ref = spec$n_ref,
        n_col = spec$n_col,
        validated = spec$validated,
        source_descriptor = spec$source_descriptor,
        cache_path = spec$cache_path %||% NULL,
        plan = spec$plan %||% NULL
    )
}

save_prepared_cache <- function(ref, cache_path) {
    ref <- validate_prepared_reference(ref)
    cache_path <- normalize_cache_path(cache_path)
    if (is.null(ref$source_descriptor)) {
        stop("Persistent prepared caches require `x` to be a `bigmemory::big.matrix` so its descriptor can be stored", call. = FALSE)
    }
    saveRDS(
        list(
            version = as.character(utils::packageVersion("bigKNN")),
            prepared = serialize_prepared_reference(ref)
        ),
        file = cache_path
    )
    normalizePath(cache_path, winslash = "/", mustWork = FALSE)
}

resolve_bigmatrix_object <- function(x, arg = "x") {
    if (methods::is(x, "big.matrix")) {
        return(x)
    }
    if (inherits(x, "bigknn_prepared")) {
        ref <- validate_prepared_reference(x)
        if (is.null(ref$source_descriptor)) {
            stop(sprintf("`%s` must carry a serializable descriptor for row-wise access", arg), call. = FALSE)
        }
        return(attach_bigmatrix_descriptor(ref$source_descriptor, paste0(arg, "$source_descriptor")))
    }
    stop(sprintf("`%s` must be a `bigmemory::big.matrix` or prepared reference with a descriptor", arg), call. = FALSE)
}

bigmatrix_type <- function(x, arg) {
    if (!requireNamespace("bigmemory", quietly = TRUE)) {
        stop("`bigmemory` must be installed to inspect big.matrix storage types", call. = FALSE)
    }
    descriptor <- bigmemory::describe(x)
    type <- descriptor@description$type
    if (is.null(type) || !nzchar(type)) {
        stop(sprintf("Could not determine the storage type for `%s`", arg), call. = FALSE)
    }
    type
}

validate_edge_destination <- function(x, arg, expected_rows, kind = c("index", "value")) {
    kind <- match.arg(kind)
    if (!methods::is(x, "big.matrix")) {
        stop(sprintf("`%s` must be a writable `bigmemory::big.matrix`", arg), call. = FALSE)
    }
    if (nrow(x) != expected_rows || ncol(x) != 1L) {
        stop(sprintf("`%s` must have dimensions %d x 1", arg, expected_rows), call. = FALSE)
    }
    type <- bigmatrix_type(x, arg)
    if (identical(kind, "index")) {
        if (!type %in% c("integer", "double")) {
            stop(sprintf("`%s` must store integers or doubles", arg), call. = FALSE)
        }
    } else if (!identical(type, "double")) {
        stop(sprintf("`%s` must store doubles", arg), call. = FALSE)
    }
    invisible(x)
}

write_bigmatrix_column <- function(x, start, values) {
    if (length(values) == 0L) {
        return(invisible(x))
    }
    end <- start + length(values) - 1L
    x[start:end, 1] <- values
    invisible(x)
}

extract_query_block <- function(query, rows) {
    if (methods::is(query, "big.matrix")) {
        out <- query[rows, , drop = FALSE]
        storage.mode(out) <- "double"
        return(out)
    }
    if (methods::is(query, "sparseMatrix")) {
        out <- as.matrix(query[rows, , drop = FALSE])
        storage.mode(out) <- "double"
        return(out)
    }
    out <- query[rows, , drop = FALSE]
    storage.mode(out) <- "double"
    out
}

build_radius_edges <- function(result, include_distance = TRUE) {
    counts <- as.integer(result$n_match)
    from <- rep(seq_len(result$n_query), times = counts)
    if (include_distance) {
        data.frame(
            from = from,
            to = as.integer(result$index),
            distance = as.numeric(result$distance),
            row.names = NULL
        )
    } else {
        data.frame(
            from = from,
            to = as.integer(result$index),
            weight = rep.int(1, length(result$index)),
            row.names = NULL
        )
    }
}

#' Build an execution plan for exact search
#'
#' @param x A `bigmemory::big.matrix`, external pointer, or prepared reference.
#' @param metric Distance metric. Supported values are `"euclidean"`,
#'   `"sqeuclidean"`, and `"cosine"`.
#' @param memory_budget Memory budget expressed in bytes or a compact size string
#'   such as `"2GB"`.
#' @param num_threads Requested thread count forwarded to common BLAS/OpenMP
#'   environment variables during execution.
#' @param progress Logical flag controlling progress reporting for plan-aware
#'   calls.
#'
#' @return An object of class `"bigknn_plan"`.
#'
#' @export
knn_plan_bigmatrix <- function(x,
                               metric = "euclidean",
                               memory_budget = "2GB",
                               num_threads = getOption("bigKNN.num_threads", 1L),
                               progress = getOption("bigKNN.progress", interactive())) {
    shape <- reference_shape(x)
    metric <- if (inherits(x, "bigknn_prepared") && missing(metric)) shape$metric else normalize_metric(metric)
    memory_budget_bytes <- parse_memory_budget(memory_budget)
    num_threads <- normalize_num_threads(num_threads)
    progress <- normalize_progress_flag(progress)
    block_size <- estimate_block_size(shape$n_col, memory_budget_bytes, shape$n_ref, shape$n_ref)

    new_knn_plan(
        metric = metric,
        memory_budget_bytes = memory_budget_bytes,
        block_size = block_size,
        num_threads = num_threads,
        progress = progress,
        n_ref = shape$n_ref,
        n_col = shape$n_col
    )
}

#' Load a serialized prepared reference
#'
#' @param cache_path Path previously written by [knn_prepare_bigmatrix()] with
#'   `cache_path =`.
#'
#' @return An object of class `"bigknn_prepared"`.
#'
#' @export
knn_load_prepared <- function(cache_path) {
    cache_path <- normalize_cache_path(cache_path)
    payload <- readRDS(cache_path)
    spec <- payload$prepared %||% payload
    ref <- restore_prepared_reference(spec)
    ref$cache_path <- normalizePath(cache_path, winslash = "/", mustWork = FALSE)
    ref
}

#' Validate a prepared reference
#'
#' @param ref A prepared reference returned by [knn_prepare_bigmatrix()] or
#'   [knn_load_prepared()].
#'
#' @return Invisibly returns `TRUE` when the prepared reference is valid.
#'
#' @export
knn_validate_prepared <- function(ref) {
    ref <- validate_prepared_reference(ref)
    if (length(ref$row_cache) != ref$n_ref) {
        stop("`ref$row_cache` has incompatible length", call. = FALSE)
    }
    if (!is.null(ref$source_descriptor)) {
        source <- attach_bigmatrix_descriptor(ref$source_descriptor, "ref$source_descriptor")
        if (nrow(source) != ref$n_ref || ncol(source) != ref$n_col) {
            stop("Prepared reference descriptor does not match cached dimensions", call. = FALSE)
        }
    }
    invisible(TRUE)
}

#' Build an exact radius graph from a `bigmemory::big.matrix`
#'
#' @param x A `bigmemory::big.matrix`, external pointer, or prepared reference.
#' @param radius Distance threshold for including an edge.
#' @param metric Distance metric. Supported values are `"euclidean"`,
#'   `"sqeuclidean"`, and `"cosine"`.
#' @param plan Optional execution plan returned by [knn_plan_bigmatrix()].
#' @param block_size Number of rows to process per query and reference block.
#' @param include_distance Logical flag controlling whether graph edges store
#'   distances or unit weights.
#' @param format Output format. One of `"edge_list"`, `"triplet"`, or
#'   `"dgCMatrix"`.
#' @param symmetrize How directed radius edges should be combined. One of
#'   `"none"`, `"union"`, or `"mutual"`.
#' @param exclude_self Logical flag controlling whether self loops are
#'   suppressed.
#' @param sort Logical flag controlling whether each query's matches are sorted
#'   by distance and then by index.
#'
#' @return A graph representation in the requested `format`.
#'
#' @export
radius_graph_bigmatrix <- function(x,
                                   radius,
                                   metric = "euclidean",
                                   plan = NULL,
                                   block_size = knn_default_block_size(),
                                   include_distance = TRUE,
                                   format = c("edge_list", "triplet", "dgCMatrix"),
                                   symmetrize = c("none", "union", "mutual"),
                                   exclude_self = TRUE,
                                   sort = TRUE) {
    include_distance <- normalize_include_distance(include_distance)
    format <- normalize_graph_format(format)
    symmetrize <- normalize_symmetrize(symmetrize)
    result <- radius_bigmatrix(
        x = x,
        radius = radius,
        metric = metric,
        plan = plan,
        block_size = block_size,
        exclude_self = exclude_self,
        sort = sort
    )

    value_name <- if (include_distance) "distance" else "weight"
    edges <- build_radius_edges(result, include_distance = include_distance)
    edges <- symmetrize_knn_edges(edges, symmetrize, value_name)
    format_graph_output(
        edges = edges,
        format = format,
        n_vertices = result$n_query,
        value_name = value_name,
        symmetric = !identical(symmetrize, "none")
    )
}

#' Coerce bigKNN outputs to edge-list form
#'
#' @param x A bigKNN result or graph object.
#' @param include_distance Logical flag controlling whether distances are kept
#'   when coercing raw kNN or radius results.
#'
#' @return A data frame with columns `from`, `to`, and either `distance` or
#'   `weight`.
#'
#' @export
as_edge_list <- function(x, include_distance = TRUE) {
    include_distance <- normalize_include_distance(include_distance)

    if (inherits(x, "bigknn_graph_edge_list")) {
        return(as.data.frame(x))
    }

    if (inherits(x, "bigknn_graph_triplet")) {
        value_name <- attr(x, "value_name") %||% "x"
        out <- data.frame(
            from = as.integer(x$i),
            to = as.integer(x$j),
            row.names = NULL
        )
        out[[value_name]] <- as.numeric(x$x)
        return(out)
    }

    if (inherits(x, "bigknn_knn_result")) {
        return(build_directed_knn_edges(x, include_distance = include_distance))
    }

    if (inherits(x, "bigknn_radius_result")) {
        return(build_radius_edges(x, include_distance = include_distance))
    }

    if (methods::is(x, "sparseMatrix")) {
        summary_x <- Matrix::summary(x)
        value_name <- attr(x, "bigknn_graph")$value_name %||% "value"
        out <- data.frame(
            from = as.integer(summary_x$i),
            to = as.integer(summary_x$j),
            row.names = NULL
        )
        out[[value_name]] <- as.numeric(summary_x$x)
        return(out)
    }

    stop("`x` does not have a supported edge-list coercion", call. = FALSE)
}

#' Coerce bigKNN outputs to sparse-triplet form
#'
#' @param x A bigKNN result or graph object.
#' @param include_distance Logical flag controlling whether distances are kept
#'   when coercing raw kNN or radius results.
#'
#' @return A triplet list with components `i`, `j`, `x`, and `Dim`.
#'
#' @export
as_triplet <- function(x, include_distance = TRUE) {
    edges <- as_edge_list(x, include_distance = include_distance)
    value_name <- names(edges)[3L]
    n_vertices <- attr(x, "bigknn_graph")$n_vertices %||% max(c(edges$from, edges$to, 0L))
    format_graph_output(
        edges = edges,
        format = "triplet",
        n_vertices = n_vertices,
        value_name = value_name,
        symmetric = isTRUE(attr(x, "bigknn_graph")$symmetric)
    )
}

#' Coerce bigKNN outputs to a sparse matrix
#'
#' @param x A bigKNN result or graph object.
#' @param include_distance Logical flag controlling whether distances are kept
#'   when coercing raw kNN or radius results.
#'
#' @return A `Matrix::dgCMatrix`.
#'
#' @export
as_sparse_matrix <- function(x, include_distance = TRUE) {
    edges <- as_edge_list(x, include_distance = include_distance)
    value_name <- names(edges)[3L]
    n_vertices <- attr(x, "bigknn_graph")$n_vertices %||% max(c(edges$from, edges$to, 0L))
    format_graph_output(
        edges = edges,
        format = "dgCMatrix",
        n_vertices = n_vertices,
        value_name = value_name,
        symmetric = isTRUE(attr(x, "bigknn_graph")$symmetric)
    )
}

filter_self_knn_block <- function(result, rows, k) {
    out_index <- matrix(NA_integer_, nrow = length(rows), ncol = k)
    out_distance <- matrix(NA_real_, nrow = length(rows), ncol = k)
    for (i in seq_along(rows)) {
        keep <- result$index[i, ] != rows[i]
        idx <- result$index[i, keep]
        dist <- result$distance[i, keep]
        if (length(idx) < k) {
            stop("Unable to exclude self rows while preserving the requested `k`", call. = FALSE)
        }
        out_index[i, ] <- idx[seq_len(k)]
        out_distance[i, ] <- dist[seq_len(k)]
    }
    list(index = out_index, distance = out_distance)
}

serialize_bigmatrix_for_job <- function(x, arg) {
    if (!methods::is(x, "big.matrix")) {
        stop(sprintf("`%s` must be a `bigmemory::big.matrix` when checkpointing or resuming jobs", arg), call. = FALSE)
    }
    maybe_describe_bigmatrix(x)
}

counts_to_offsets_r <- function(counts) {
    counts <- as.integer(counts)
    cumsum(c(1L, counts))
}

descriptor_source_signature <- function(descriptor) {
    if (methods::is(descriptor, "big.matrix")) {
        descriptor <- bigmemory::describe(descriptor)
    }
    fields <- descriptor@description
    fields[c("rowOffset", "colOffset", "nrow", "ncol", "rowNames", "colNames")] <- NULL
    fields
}

descriptor_same_source <- function(lhs, rhs) {
    identical(descriptor_source_signature(lhs), descriptor_source_signature(rhs))
}

serialize_query_for_job <- function(query, source) {
    source_descriptor <- maybe_describe_bigmatrix(source)

    if (is.null(query)) {
        return(list(
            kind = "self",
            payload = NULL,
            n_query = nrow(source),
            same_source = TRUE,
            row_offset = 0L
        ))
    }

    if (methods::is(query, "big.matrix")) {
        descriptor <- bigmemory::describe(query)
        return(list(
            kind = "bigmatrix",
            payload = descriptor,
            n_query = nrow(query),
            same_source = descriptor_same_source(descriptor, source_descriptor),
            row_offset = as.integer(descriptor@description$rowOffset[1])
        ))
    }

    if (identical(typeof(query), "externalptr")) {
        stop("Checkpointed jobs do not support external-pointer `query` inputs; pass a `bigmemory::big.matrix`, numeric matrix, sparse matrix, or `NULL`", call. = FALSE)
    }

    if (methods::is(query, "sparseMatrix")) {
        return(list(
            kind = "sparse",
            payload = query,
            n_query = nrow(query),
            same_source = FALSE,
            row_offset = NA_integer_
        ))
    }

    if (is.matrix(query) && is.numeric(query)) {
        storage.mode(query) <- "double"
        return(list(
            kind = "dense",
            payload = query,
            n_query = nrow(query),
            same_source = FALSE,
            row_offset = NA_integer_
        ))
    }

    stop("Checkpointed jobs require `query` to be `NULL`, a `bigmemory::big.matrix`, a numeric matrix, or a sparse matrix", call. = FALSE)
}

restore_query_for_job <- function(spec, ref) {
    if (identical(spec$kind, "self")) {
        source <- resolve_bigmatrix_object(ref)
        return(list(
            source = source,
            n_query = nrow(source),
            same_source = TRUE,
            row_offset = 0L
        ))
    }

    if (identical(spec$kind, "bigmatrix")) {
        source <- attach_bigmatrix_descriptor(spec$payload, "query")
        return(list(
            source = source,
            n_query = nrow(source),
            same_source = isTRUE(spec$same_source),
            row_offset = as.integer(spec$row_offset %||% 0L)
        ))
    }

    if (identical(spec$kind, "dense") || identical(spec$kind, "sparse")) {
        return(list(
            source = spec$payload,
            n_query = nrow(spec$payload),
            same_source = FALSE,
            row_offset = NA_integer_
        ))
    }

    stop("Unsupported checkpointed query type", call. = FALSE)
}

radius_self_ids_for_block <- function(query_info, rows) {
    if (!isTRUE(query_info$same_source)) {
        return(NULL)
    }
    as.integer(query_info$row_offset + rows)
}

filter_self_radius_block <- function(result, self_ids = NULL) {
    if (is.null(self_ids)) {
        return(list(
            index = as.integer(result$index),
            distance = as.numeric(result$distance),
            n_match = as.integer(result$n_match)
        ))
    }

    offset <- as.integer(result$offset)
    out_index <- vector("list", length(self_ids))
    out_distance <- vector("list", length(self_ids))
    counts <- integer(length(self_ids))

    for (i in seq_along(self_ids)) {
        start <- offset[i]
        end <- offset[i + 1L] - 1L
        if (start > end) {
            next
        }
        keep <- result$index[start:end] != self_ids[i]
        out_index[[i]] <- as.integer(result$index[start:end][keep])
        out_distance[[i]] <- as.numeric(result$distance[start:end][keep])
        counts[i] <- sum(keep)
    }

    list(
        index = unlist(out_index, use.names = FALSE),
        distance = unlist(out_distance, use.names = FALSE),
        n_match = counts
    )
}

new_job_result <- function(checkpoint_path, status, n_query, n_edge, k, metric, backend = "bruteforce") {
    structure(
        list(
            checkpoint_path = checkpoint_path,
            status = status,
            n_query = as.integer(n_query),
            n_edge = as.integer(n_edge),
            k = as.integer(k),
            metric = metric,
            backend = backend
        ),
        class = "bigknn_job"
    )
}

run_knn_graph_stream_job <- function(spec) {
    ref <- restore_prepared_reference(spec$prepared)
    plan <- spec$plan %||% ref$plan
    source <- resolve_bigmatrix_object(ref)
    xp_from <- attach_bigmatrix_descriptor(spec$xp_from_descriptor, "xpFrom")
    xp_to <- attach_bigmatrix_descriptor(spec$xp_to_descriptor, "xpTo")
    xp_value <- if (!is.null(spec$xp_value_descriptor)) {
        attach_bigmatrix_descriptor(spec$xp_value_descriptor, "xpValue")
    } else {
        NULL
    }

    total_edges <- ref$n_ref * spec$k
    validate_edge_destination(xp_from, "xpFrom", total_edges, "index")
    validate_edge_destination(xp_to, "xpTo", total_edges, "index")
    if (!is.null(xp_value)) {
        validate_edge_destination(xp_value, "xpValue", total_edges, "value")
    }

    block_size <- resolve_block_size_with_plan(ref$block_size, plan)
    next_row <- as.integer(spec$next_row %||% 1L)
    next_edge <- as.integer(spec$next_edge %||% 1L)

    if (next_row > ref$n_ref) {
        spec$status <- "completed"
        if (!is.null(spec$checkpoint_path)) {
            saveRDS(spec, file = spec$checkpoint_path)
        }
        return(new_job_result(spec$checkpoint_path, "completed", ref$n_ref, total_edges, spec$k, ref$metric))
    }

    with_plan_execution(plan, {
        for (block_start in seq.int(next_row, ref$n_ref, by = block_size)) {
            block_end <- min(ref$n_ref, block_start + block_size - 1L)
            rows <- seq.int(block_start, block_end)
            query_block <- source[rows, , drop = FALSE]
            storage.mode(query_block) <- "double"
            raw <- knn_search_prepared(
                ref = ref,
                query = query_block,
                k = spec$k + 1L,
                block_size = block_size,
                plan = plan,
                exclude_self = FALSE
            )
            filtered <- filter_self_knn_block(raw, rows, spec$k)

            from <- rep(rows, each = spec$k)
            to <- as.integer(t(filtered$index))
            write_bigmatrix_column(xp_from, next_edge, from)
            write_bigmatrix_column(xp_to, next_edge, to)
            if (!is.null(xp_value)) {
                values <- if (isTRUE(spec$include_distance)) as.numeric(t(filtered$distance)) else rep.int(1, length(to))
                write_bigmatrix_column(xp_value, next_edge, values)
            }

            next_edge <- next_edge + length(from)
            spec$next_row <- block_end + 1L
            spec$next_edge <- next_edge
            spec$status <- if (spec$next_row > ref$n_ref) "completed" else "running"
            if (!is.null(spec$checkpoint_path)) {
                saveRDS(spec, file = spec$checkpoint_path)
            }
        }
    })

    spec$status <- "completed"
    spec$next_row <- ref$n_ref + 1L
    spec$next_edge <- total_edges + 1L
    if (!is.null(spec$checkpoint_path)) {
        saveRDS(spec, file = spec$checkpoint_path)
    }
    new_job_result(spec$checkpoint_path, "completed", ref$n_ref, total_edges, spec$k, ref$metric)
}

#' Stream exact radius-search results into destination `big.matrix` objects with checkpoints
#'
#' @param x A `bigmemory::big.matrix` or prepared reference with a stored
#'   descriptor.
#' @param query Optional query source. Supply `NULL` for self-search, another
#'   `big.matrix`, or a dense/sparse matrix.
#' @param xpIndex A writable single-column `bigmemory::big.matrix` that receives
#'   flattened 1-based neighbour indices.
#' @param xpDistance Optional writable single-column `bigmemory::big.matrix`
#'   that receives flattened neighbour distances.
#' @param xpOffset A writable single-column `bigmemory::big.matrix` that
#'   receives 1-based offsets into the flattened output vectors.
#' @param radius Distance threshold for including a neighbour.
#' @param metric Distance metric. Supported values are `"euclidean"`,
#'   `"sqeuclidean"`, and `"cosine"`.
#' @param plan Optional execution plan returned by [knn_plan_bigmatrix()].
#' @param block_size Number of query rows to process per block.
#' @param exclude_self Logical flag controlling whether self matches are removed
#'   when `query` references the same source as `x`.
#' @param sort Logical flag controlling whether each query's matches are sorted
#'   by distance and then by index.
#' @param checkpoint_path Optional path for a resumable job checkpoint.
#'
#' @return An object of class `"bigknn_job"`.
#'
#' @export
radius_stream_job_bigmatrix <- function(x,
                                        query = NULL,
                                        xpIndex,
                                        xpDistance = NULL,
                                        xpOffset,
                                        radius,
                                        metric = "euclidean",
                                        plan = NULL,
                                        block_size = knn_default_block_size(),
                                        exclude_self = is.null(query),
                                        sort = TRUE,
                                        checkpoint_path = NULL) {
    radius <- normalize_radius(radius)
    exclude_self <- normalize_exclude_self(exclude_self)
    sort <- normalize_sort(sort)
    ref <- as_prepared_reference(
        x = x,
        metric = resolve_metric_argument(x, metric, missing(metric), plan),
        block_size = block_size,
        validate = TRUE,
        plan = plan
    )
    source <- resolve_bigmatrix_object(x)
    query_spec <- serialize_query_for_job(query, source)

    spec <- list(
        type = "radius_stream",
        checkpoint_path = if (is.null(checkpoint_path)) NULL else normalize_cache_path(checkpoint_path, "checkpoint_path"),
        status = "running",
        phase = "count",
        radius = radius,
        exclude_self = exclude_self,
        sort = sort,
        prepared = serialize_prepared_reference(ref),
        plan = plan %||% ref$plan,
        query_spec = query_spec,
        xp_index_descriptor = serialize_bigmatrix_for_job(xpIndex, "xpIndex"),
        xp_distance_descriptor = if (is.null(xpDistance)) NULL else serialize_bigmatrix_for_job(xpDistance, "xpDistance"),
        xp_offset_descriptor = serialize_bigmatrix_for_job(xpOffset, "xpOffset"),
        counts = integer(query_spec$n_query),
        total_matches = NULL,
        next_row = 1L
    )

    if (!is.null(spec$checkpoint_path)) {
        saveRDS(spec, file = spec$checkpoint_path)
    }
    run_radius_stream_job(spec)
}

run_radius_stream_job <- function(spec) {
    ref <- restore_prepared_reference(spec$prepared)
    plan <- spec$plan %||% ref$plan
    query_info <- restore_query_for_job(spec$query_spec, ref)
    xp_index <- attach_bigmatrix_descriptor(spec$xp_index_descriptor, "xpIndex")
    xp_distance <- if (!is.null(spec$xp_distance_descriptor)) {
        attach_bigmatrix_descriptor(spec$xp_distance_descriptor, "xpDistance")
    } else {
        NULL
    }
    xp_offset <- attach_bigmatrix_descriptor(spec$xp_offset_descriptor, "xpOffset")

    block_size <- resolve_block_size_with_plan(ref$block_size, plan)
    counts <- as.integer(spec$counts %||% integer(query_info$n_query))

    save_checkpoint <- function() {
        if (!is.null(spec$checkpoint_path)) {
            saveRDS(spec, file = spec$checkpoint_path)
        }
    }

    if (identical(spec$phase, "count")) {
        for (block_start in seq.int(as.integer(spec$next_row %||% 1L), query_info$n_query, by = block_size)) {
            block_end <- min(query_info$n_query, block_start + block_size - 1L)
            rows <- seq.int(block_start, block_end)
            query_block <- extract_query_block(query_info$source, rows)
            block_counts <- count_within_radius_bigmatrix(
                x = ref,
                query = query_block,
                radius = spec$radius,
                metric = ref$metric,
                block_size = block_size,
                plan = plan,
                exclude_self = FALSE
            )
            if (isTRUE(spec$exclude_self) && isTRUE(query_info$same_source)) {
                block_counts <- pmax(as.integer(block_counts) - 1L, 0L)
            }
            counts[rows] <- as.integer(block_counts)
            spec$counts <- counts
            spec$next_row <- block_end + 1L
            save_checkpoint()
        }

        spec$total_matches <- sum(counts)
        offsets <- counts_to_offsets_r(counts)
        validate_edge_destination(xp_index, "xpIndex", spec$total_matches, "index")
        if (!is.null(xp_distance)) {
            validate_edge_destination(xp_distance, "xpDistance", spec$total_matches, "value")
        }
        validate_edge_destination(xp_offset, "xpOffset", query_info$n_query + 1L, "index")
        write_bigmatrix_column(xp_offset, 1L, offsets)

        spec$phase <- "collect"
        spec$next_row <- 1L
        spec$status <- if (query_info$n_query == 0L) "completed" else "running"
        save_checkpoint()
    }

    offsets <- counts_to_offsets_r(counts)
    total_matches <- as.integer(spec$total_matches %||% sum(counts))
    validate_edge_destination(xp_index, "xpIndex", total_matches, "index")
    if (!is.null(xp_distance)) {
        validate_edge_destination(xp_distance, "xpDistance", total_matches, "value")
    }
    validate_edge_destination(xp_offset, "xpOffset", query_info$n_query + 1L, "index")
    write_bigmatrix_column(xp_offset, 1L, offsets)

    if (identical(spec$phase, "collect")) {
        for (block_start in seq.int(as.integer(spec$next_row %||% 1L), query_info$n_query, by = block_size)) {
            block_end <- min(query_info$n_query, block_start + block_size - 1L)
            rows <- seq.int(block_start, block_end)
            query_block <- extract_query_block(query_info$source, rows)
            block_result <- radius_bigmatrix(
                x = ref,
                query = query_block,
                radius = spec$radius,
                metric = ref$metric,
                block_size = block_size,
                plan = plan,
                exclude_self = FALSE,
                sort = spec$sort
            )
            self_ids <- if (isTRUE(spec$exclude_self) && isTRUE(query_info$same_source)) {
                radius_self_ids_for_block(query_info, rows)
            } else {
                NULL
            }
            filtered <- filter_self_radius_block(block_result, self_ids)
            expected_length <- sum(counts[rows])
            if (length(filtered$index) != expected_length) {
                stop("Checkpointed radius streaming produced an unexpected number of matches")
            }
            write_start <- offsets[rows[1L]]
            if (expected_length > 0L) {
                write_bigmatrix_column(xp_index, write_start, filtered$index)
                if (!is.null(xp_distance)) {
                    write_bigmatrix_column(xp_distance, write_start, filtered$distance)
                }
            }
            spec$next_row <- block_end + 1L
            spec$status <- if (spec$next_row > query_info$n_query) "completed" else "running"
            save_checkpoint()
        }
    }

    spec$status <- "completed"
    spec$next_row <- query_info$n_query + 1L
    save_checkpoint()
    new_job_result(spec$checkpoint_path, "completed", query_info$n_query, total_matches, NA_integer_, ref$metric, backend = "radius-stream")
}

#' Stream a directed exact kNN graph into destination `big.matrix` objects
#'
#' @param x A `bigmemory::big.matrix` or prepared reference with a stored
#'   descriptor.
#' @param k Number of neighbours per row.
#' @param xpFrom Writable single-column `bigmemory::big.matrix` receiving source
#'   vertex ids.
#' @param xpTo Writable single-column `bigmemory::big.matrix` receiving target
#'   vertex ids.
#' @param xpValue Optional writable single-column `bigmemory::big.matrix`
#'   receiving distances or unit weights.
#' @param metric Distance metric. Supported values are `"euclidean"`,
#'   `"sqeuclidean"`, and `"cosine"`.
#' @param plan Optional execution plan returned by [knn_plan_bigmatrix()].
#' @param block_size Number of rows to process per query and reference block.
#' @param include_distance Logical flag controlling whether `xpValue` stores
#'   distances or unit weights.
#' @param checkpoint_path Optional path for a resumable job checkpoint.
#'
#' @return An object of class `"bigknn_job"`.
#'
#' @export
knn_graph_stream_bigmatrix <- function(x,
                                       k,
                                       xpFrom,
                                       xpTo,
                                       xpValue = NULL,
                                       metric = "euclidean",
                                       plan = NULL,
                                       block_size = knn_default_block_size(),
                                       include_distance = TRUE,
                                       checkpoint_path = NULL) {
    k <- normalize_k(k)
    include_distance <- normalize_include_distance(include_distance)
    ref <- as_prepared_reference(
        x = x,
        metric = resolve_metric_argument(x, metric, missing(metric), plan),
        block_size = block_size,
        validate = TRUE,
        plan = plan
    )
    source <- resolve_bigmatrix_object(x)
    total_edges <- ref$n_ref * k
    validate_edge_destination(xpFrom, "xpFrom", total_edges, "index")
    validate_edge_destination(xpTo, "xpTo", total_edges, "index")
    if (!is.null(xpValue)) {
        validate_edge_destination(xpValue, "xpValue", total_edges, "value")
    }

    spec <- list(
        type = "knn_graph_stream",
        checkpoint_path = if (is.null(checkpoint_path)) NULL else normalize_cache_path(checkpoint_path, "checkpoint_path"),
        status = "running",
        k = k,
        include_distance = include_distance,
        prepared = serialize_prepared_reference(ref),
        plan = plan %||% ref$plan,
        source_descriptor = maybe_describe_bigmatrix(source),
        xp_from_descriptor = serialize_bigmatrix_for_job(xpFrom, "xpFrom"),
        xp_to_descriptor = serialize_bigmatrix_for_job(xpTo, "xpTo"),
        xp_value_descriptor = if (is.null(xpValue)) NULL else serialize_bigmatrix_for_job(xpValue, "xpValue"),
        next_row = 1L,
        next_edge = 1L
    )

    if (!is.null(spec$checkpoint_path)) {
        saveRDS(spec, file = spec$checkpoint_path)
    }
    run_knn_graph_stream_job(spec)
}

#' Resume a checkpointed bigKNN job
#'
#' @param checkpoint_path Path previously created by
#'   [knn_graph_stream_bigmatrix()] or [radius_stream_job_bigmatrix()].
#'
#' @return An object of class `"bigknn_job"`.
#'
#' @export
resume_knn_job <- function(checkpoint_path) {
    checkpoint_path <- normalize_cache_path(checkpoint_path, "checkpoint_path")
    spec <- readRDS(checkpoint_path)
    if (!spec$type %in% c("knn_graph_stream", "radius_stream")) {
        stop("Unsupported checkpoint type", call. = FALSE)
    }
    if (identical(spec$status, "completed")) {
        ref <- restore_prepared_reference(spec$prepared)
        if (identical(spec$type, "knn_graph_stream")) {
            return(new_job_result(checkpoint_path, "completed", ref$n_ref, ref$n_ref * spec$k, spec$k, ref$metric))
        }
        n_query <- as.integer(spec$query_spec$n_query)
        total_matches <- as.integer(spec$total_matches %||% sum(as.integer(spec$counts %||% integer(n_query))))
        return(new_job_result(checkpoint_path, "completed", n_query, total_matches, NA_integer_, ref$metric, backend = "radius-stream"))
    }
    spec$checkpoint_path <- checkpoint_path
    if (identical(spec$type, "knn_graph_stream")) {
        return(run_knn_graph_stream_job(spec))
    }
    run_radius_stream_job(spec)
}

extract_index_matrix <- function(x, arg) {
    if (inherits(x, "bigknn_knn_result")) {
        return(x$index)
    }
    if (is.list(x) && !is.null(x$index)) {
        return(x$index)
    }
    if (methods::is(x, "big.matrix")) {
        out <- x[, , drop = FALSE]
        storage.mode(out) <- "integer"
        return(out)
    }
    if (is.matrix(x)) {
        storage.mode(x) <- "integer"
        return(x)
    }
    stop(sprintf("`%s` must be a kNN result, matrix, or `bigmemory::big.matrix`", arg), call. = FALSE)
}

#' Compare approximate neighbours to exact truth
#'
#' @param exact Exact kNN output or index matrix.
#' @param approx_index Approximate neighbour index matrix or result object.
#' @param k Optional number of neighbours to compare.
#'
#' @return An object of class `"bigknn_recall"`.
#'
#' @export
recall_against_exact <- function(exact, approx_index, k = NULL) {
    exact_index <- extract_index_matrix(exact, "exact")
    approx_index <- extract_index_matrix(approx_index, "approx_index")

    if (nrow(exact_index) != nrow(approx_index)) {
        stop("`exact` and `approx_index` must have the same number of query rows", call. = FALSE)
    }

    max_k <- min(ncol(exact_index), ncol(approx_index))
    if (is.null(k)) {
        k <- max_k
    } else {
        k <- normalize_k(k)
        if (k > max_k) {
            stop("`k` exceeds the number of available neighbours", call. = FALSE)
        }
    }

    per_query <- numeric(nrow(exact_index))
    for (i in seq_len(nrow(exact_index))) {
        exact_row <- unique(exact_index[i, seq_len(k)])
        approx_row <- unique(approx_index[i, seq_len(k)])
        exact_row <- exact_row[!is.na(exact_row) & exact_row > 0L]
        approx_row <- approx_row[!is.na(approx_row) & approx_row > 0L]
        per_query[i] <- if (length(exact_row) == 0L) 1 else length(intersect(exact_row, approx_row)) / length(exact_row)
    }

    structure(
        list(
            overall = mean(per_query),
            per_query = per_query,
            k = as.integer(k),
            n_query = as.integer(nrow(exact_index))
        ),
        class = "bigknn_recall"
    )
}

extract_candidate_block <- function(candidate_index, rows) {
    if (methods::is(candidate_index, "big.matrix")) {
        out <- candidate_index[rows, , drop = FALSE]
    } else {
        out <- candidate_index[rows, , drop = FALSE]
    }
    storage.mode(out) <- "integer"
    out
}

normalize_candidate_index <- function(candidate_index) {
    if (inherits(candidate_index, "bigknn_knn_result")) {
        candidate_index <- candidate_index$index
    } else if (is.list(candidate_index) && !is.null(candidate_index$index)) {
        candidate_index <- candidate_index$index
    }
    if (methods::is(candidate_index, "big.matrix")) {
        return(candidate_index)
    }
    if (!is.matrix(candidate_index)) {
        stop("`candidate_index` must be a matrix, `bigmemory::big.matrix`, or kNN result", call. = FALSE)
    }
    storage.mode(candidate_index) <- "integer"
    candidate_index
}

resolve_query_source <- function(x, query) {
    if (is.null(query)) {
        source <- resolve_bigmatrix_object(x)
        return(list(source = source, n_query = nrow(source), self_query = TRUE))
    }
    if (methods::is(query, "big.matrix")) {
        return(list(source = query, n_query = nrow(query), self_query = FALSE))
    }
    if (identical(typeof(query), "externalptr")) {
        stop("`query` must be a `bigmemory::big.matrix`, numeric matrix, sparse matrix, or `NULL` for reranking", call. = FALSE)
    }
    if (methods::is(query, "sparseMatrix")) {
        return(list(source = query, n_query = nrow(query), self_query = FALSE))
    }
    if (is.matrix(query) && is.numeric(query)) {
        storage.mode(query) <- "double"
        return(list(source = query, n_query = nrow(query), self_query = FALSE))
    }
    stop("`query` must be a `bigmemory::big.matrix`, numeric matrix, sparse matrix, or `NULL`", call. = FALSE)
}

compute_block_distances <- function(query_block, ref_block, metric) {
    query_block <- as.matrix(query_block)
    ref_block <- as.matrix(ref_block)
    storage.mode(query_block) <- "double"
    storage.mode(ref_block) <- "double"

    cross <- query_block %*% t(ref_block)
    if (identical(metric, "cosine")) {
        query_norm <- sqrt(rowSums(query_block^2))
        ref_norm <- sqrt(rowSums(ref_block^2))
        if (any(query_norm <= 0) || any(ref_norm <= 0)) {
            stop("Cosine distance is undefined for zero-norm rows", call. = FALSE)
        }
        dist <- 1 - sweep(sweep(cross, 1L, query_norm, "/"), 2L, ref_norm, "/")
        pmin(pmax(dist, 0), 2)
    } else {
        query_sq <- rowSums(query_block^2)
        ref_sq <- rowSums(ref_block^2)
        dist_sq <- outer(query_sq, ref_sq, "+") - 2 * cross
        dist_sq[dist_sq < 0] <- 0
        if (identical(metric, "euclidean")) sqrt(dist_sq) else dist_sq
    }
}

#' Rerank candidate neighbours exactly against a `bigmemory::big.matrix`
#'
#' @param x A `bigmemory::big.matrix` or prepared reference with a stored
#'   descriptor.
#' @param query Query source. Supply `NULL` to rerank self-query candidates.
#' @param candidate_index Candidate neighbour indices supplied as a matrix,
#'   `bigmemory::big.matrix`, or kNN result object.
#' @param metric Distance metric. Supported values are `"euclidean"`,
#'   `"sqeuclidean"`, and `"cosine"`.
#' @param top_k Number of reranked neighbours to return. Defaults to all
#'   supplied candidate columns.
#' @param plan Optional execution plan returned by [knn_plan_bigmatrix()].
#' @param block_size Number of query rows to process at a time.
#' @param exclude_self Logical flag controlling whether self ids are removed
#'   when `query = NULL`.
#'
#' @return An object of class `"bigknn_knn_result"`.
#'
#' @export
rerank_candidates_bigmatrix <- function(x,
                                        query,
                                        candidate_index,
                                        metric = "euclidean",
                                        top_k = NULL,
                                        plan = NULL,
                                        block_size = knn_default_block_size(),
                                        exclude_self = is.null(query)) {
    ref <- as_prepared_reference(
        x = x,
        metric = resolve_metric_argument(x, metric, missing(metric), plan),
        block_size = block_size,
        validate = TRUE,
        plan = plan
    )
    source <- resolve_bigmatrix_object(x)
    query_info <- resolve_query_source(x, query)
    candidate_source <- normalize_candidate_index(candidate_index)
    if (nrow(candidate_source) != query_info$n_query) {
        stop("`candidate_index` must have one row per query row", call. = FALSE)
    }

    if (is.null(top_k)) {
        top_k <- ncol(candidate_source)
    } else {
        top_k <- normalize_k(top_k)
    }
    block_size <- resolve_block_size_with_plan(block_size, plan %||% ref$plan)
    exclude_self <- normalize_exclude_self(exclude_self)

    index <- matrix(NA_integer_, nrow = query_info$n_query, ncol = top_k)
    distance <- matrix(NA_real_, nrow = query_info$n_query, ncol = top_k)

    with_plan_execution(plan %||% ref$plan, {
        for (block_start in seq.int(1L, query_info$n_query, by = block_size)) {
            block_end <- min(query_info$n_query, block_start + block_size - 1L)
            rows <- seq.int(block_start, block_end)
            query_block <- extract_query_block(query_info$source, rows)
            candidate_block <- extract_candidate_block(candidate_source, rows)

            row_candidates <- vector("list", length(rows))
            for (i in seq_along(rows)) {
                candidates <- unique(as.integer(candidate_block[i, ]))
                candidates <- candidates[!is.na(candidates) & candidates > 0L & candidates <= ref$n_ref]
                if (exclude_self && query_info$self_query) {
                    candidates <- candidates[candidates != rows[i]]
                }
                row_candidates[[i]] <- candidates
            }

            unique_candidates <- sort(unique(unlist(row_candidates, use.names = FALSE)))
            if (length(unique_candidates) == 0L) {
                next
            }

            ref_block <- source[unique_candidates, , drop = FALSE]
            storage.mode(ref_block) <- "double"
            dist_block <- compute_block_distances(query_block, ref_block, ref$metric)
            candidate_lookup <- seq_along(unique_candidates)
            names(candidate_lookup) <- as.character(unique_candidates)

            for (i in seq_along(rows)) {
                candidates <- row_candidates[[i]]
                if (length(candidates) == 0L) {
                    next
                }
                local <- unname(candidate_lookup[as.character(candidates)])
                ord <- order(dist_block[i, local], candidates)
                keep <- ord[seq_len(min(top_k, length(ord)))]
                chosen <- candidates[keep]
                chosen_dist <- dist_block[i, local[keep]]
                index[rows[i], seq_along(chosen)] <- chosen
                distance[rows[i], seq_along(chosen_dist)] <- chosen_dist
            }
        }
    })

    new_knn_result(
        index = index,
        distance = distance,
        k = top_k,
        metric = ref$metric,
        n_ref = ref$n_ref,
        n_query = query_info$n_query,
        exact = TRUE,
        backend = "candidate-rerank"
    )
}

#' @export
#' @noRd
as.data.frame.bigknn_knn_result <- function(x, ...) {
    as_edge_list(x, ...)
}

#' @export
#' @noRd
as.data.frame.bigknn_radius_result <- function(x, ...) {
    as_edge_list(x, ...)
}

#' @export
#' @noRd
print.bigknn_plan <- function(x, ...) {
    cat("<bigknn_plan>\n")
    cat("  metric: ", x$metric, "\n", sep = "")
    cat("  memory_budget: ", x$memory_budget, "\n", sep = "")
    cat("  block_size: ", x$block_size, "\n", sep = "")
    cat("  num_threads: ", x$num_threads, "\n", sep = "")
    cat("  shape: ", x$n_ref, " x ", x$n_col, "\n", sep = "")
    invisible(x)
}

#' @export
#' @noRd
summary.bigknn_plan <- function(object, ...) {
    object
}

#' @export
#' @noRd
print.bigknn_prepared <- function(x, ...) {
    cat("<bigknn_prepared>\n")
    cat("  metric: ", x$metric, "\n", sep = "")
    cat("  block_size: ", x$block_size, "\n", sep = "")
    cat("  shape: ", x$n_ref, " x ", x$n_col, "\n", sep = "")
    cat("  validated: ", isTRUE(x$validated), "\n", sep = "")
    if (!is.null(x$cache_path)) {
        cat("  cache_path: ", x$cache_path, "\n", sep = "")
    }
    invisible(x)
}

#' @export
#' @noRd
summary.bigknn_prepared <- function(object, ...) {
    list(
        metric = object$metric,
        block_size = object$block_size,
        n_ref = object$n_ref,
        n_col = object$n_col,
        validated = object$validated,
        cache_path = object$cache_path %||% NULL
    )
}

#' @export
#' @noRd
print.bigknn_knn_result <- function(x, ...) {
    cat("<bigknn_knn_result>\n")
    cat("  metric: ", x$metric, "\n", sep = "")
    cat("  k: ", x$k, "\n", sep = "")
    cat("  queries: ", x$n_query, "\n", sep = "")
    cat("  references: ", x$n_ref, "\n", sep = "")
    cat("  backend: ", x$backend, "\n", sep = "")
    invisible(x)
}

#' @export
#' @noRd
summary.bigknn_knn_result <- function(object, ...) {
    list(
        metric = object$metric,
        k = object$k,
        n_query = object$n_query,
        n_ref = object$n_ref,
        backend = object$backend,
        exact = object$exact
    )
}

#' @export
#' @noRd
print.bigknn_radius_result <- function(x, ...) {
    cat("<bigknn_radius_result>\n")
    cat("  metric: ", x$metric, "\n", sep = "")
    cat("  radius: ", x$radius, "\n", sep = "")
    cat("  queries: ", x$n_query, "\n", sep = "")
    cat("  references: ", x$n_ref, "\n", sep = "")
    cat("  matches: ", sum(x$n_match), "\n", sep = "")
    invisible(x)
}

#' @export
#' @noRd
summary.bigknn_radius_result <- function(object, ...) {
    list(
        metric = object$metric,
        radius = object$radius,
        n_query = object$n_query,
        n_ref = object$n_ref,
        total_matches = sum(object$n_match),
        backend = object$backend,
        exact = object$exact
    )
}

#' @export
#' @noRd
print.bigknn_job <- function(x, ...) {
    cat("<bigknn_job>\n")
    cat("  status: ", x$status, "\n", sep = "")
    cat("  metric: ", x$metric, "\n", sep = "")
    cat("  queries: ", x$n_query, "\n", sep = "")
    cat("  edges: ", x$n_edge, "\n", sep = "")
    if (!is.null(x$checkpoint_path)) {
        cat("  checkpoint_path: ", x$checkpoint_path, "\n", sep = "")
    }
    invisible(x)
}

#' @export
#' @noRd
print.bigknn_recall <- function(x, ...) {
    cat("<bigknn_recall>\n")
    cat("  overall: ", sprintf("%.4f", x$overall), "\n", sep = "")
    cat("  k: ", x$k, "\n", sep = "")
    cat("  queries: ", x$n_query, "\n", sep = "")
    invisible(x)
}
