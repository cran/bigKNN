`%||%` <- function(x, y) {
    if (is.null(x)) {
        y
    } else {
        x
    }
}

knn_default_block_size <- function() {
    block_size <- getOption("bigKNN.block_size", 1024L)
    if (!is.numeric(block_size) || length(block_size) != 1L || is.na(block_size) || block_size < 1) {
        return(1024L)
    }
    as.integer(block_size)
}

knn_progress_enabled <- function(plan = NULL) {
    if (!is.null(plan)) {
        return(isTRUE(plan$progress))
    }
    isTRUE(getOption("bigKNN.progress", FALSE))
}

resolve_big_pointer <- function(x, arg, allow_null = FALSE) {
    if (allow_null && is.null(x)) {
        return(NULL)
    }
    if (methods::is(x, "big.matrix")) {
        addr <- methods::slot(x, "address")
        if (!identical(typeof(addr), "externalptr")) {
            stop(sprintf("`%s@address` must be an external pointer", arg), call. = FALSE)
        }
        return(addr)
    }
    if (typeof(x) == "externalptr") {
        return(x)
    }
    stop(sprintf("`%s` must be a bigmemory::big.matrix or external pointer", arg), call. = FALSE)
}

normalize_metric <- function(metric) {
    if (!is.character(metric) || length(metric) != 1L || is.na(metric)) {
        stop("`metric` must be a single character string", call. = FALSE)
    }
    metric <- tolower(metric)
    if (!metric %in% c("euclidean", "sqeuclidean", "cosine")) {
        stop("`metric` must be one of \"euclidean\", \"sqeuclidean\", or \"cosine\"", call. = FALSE)
    }
    metric
}

metric_code <- function(metric) {
    switch(
        metric,
        euclidean = 1L,
        sqeuclidean = 2L,
        cosine = 3L,
        stop("Unsupported metric", call. = FALSE)
    )
}

normalize_k <- function(k) {
    if (!is.numeric(k) || length(k) != 1L || is.na(k) || k < 1) {
        stop("`k` must be a single positive integer", call. = FALSE)
    }
    as.integer(k)
}

normalize_block_size <- function(block_size) {
    if (!is.numeric(block_size) || length(block_size) != 1L || is.na(block_size) || block_size < 1) {
        stop("`block_size` must be a single positive integer", call. = FALSE)
    }
    as.integer(block_size)
}

normalize_exclude_self <- function(exclude_self) {
    if (!is.logical(exclude_self) || length(exclude_self) != 1L || is.na(exclude_self)) {
        stop("`exclude_self` must be TRUE or FALSE", call. = FALSE)
    }
    exclude_self
}

normalize_validate <- function(validate) {
    if (!is.logical(validate) || length(validate) != 1L || is.na(validate)) {
        stop("`validate` must be TRUE or FALSE", call. = FALSE)
    }
    validate
}

normalize_radius <- function(radius) {
    if (!is.numeric(radius) || length(radius) != 1L || is.na(radius) || radius < 0 || !is.finite(radius)) {
        stop("`radius` must be a single non-negative finite number", call. = FALSE)
    }
    as.numeric(radius)
}

normalize_sort <- function(sort) {
    if (!is.logical(sort) || length(sort) != 1L || is.na(sort)) {
        stop("`sort` must be TRUE or FALSE", call. = FALSE)
    }
    sort
}

normalize_include_distance <- function(include_distance) {
    if (!is.logical(include_distance) || length(include_distance) != 1L || is.na(include_distance)) {
        stop("`include_distance` must be TRUE or FALSE", call. = FALSE)
    }
    include_distance
}

normalize_graph_format <- function(format) {
    match.arg(format, c("edge_list", "triplet", "dgCMatrix"))
}

normalize_symmetrize <- function(symmetrize) {
    match.arg(symmetrize, c("none", "union", "mutual"))
}

normalize_weight <- function(weight) {
    match.arg(weight, c("count", "jaccard"))
}

normalize_dense_query <- function(query) {
    if (is.null(query)) {
        return(NULL)
    }
    if (!is.matrix(query) || !is.numeric(query)) {
        stop("`query` must be NULL, a bigmemory::big.matrix, an external pointer, or a numeric matrix", call. = FALSE)
    }
    storage.mode(query) <- "double"
    query
}

normalize_query_input <- function(query) {
    if (is.null(query)) {
        return(list(xp = NULL, dense = NULL))
    }
    if (methods::is(query, "big.matrix") || identical(typeof(query), "externalptr")) {
        return(list(xp = resolve_big_pointer(query, "query"), dense = NULL))
    }
    if (methods::is(query, "sparseMatrix")) {
        dense <- as.matrix(query)
        storage.mode(dense) <- "double"
        return(list(xp = NULL, dense = dense))
    }
    list(xp = NULL, dense = normalize_dense_query(query))
}

validate_prepared_reference <- function(ref) {
    if (!inherits(ref, "bigknn_prepared")) {
        stop("`ref` must be a `knn_prepare_bigmatrix()` result", call. = FALSE)
    }
    if (!identical(typeof(ref$xp_ref), "externalptr")) {
        stop("`ref$xp_ref` must be an external pointer", call. = FALSE)
    }
    ref$metric <- normalize_metric(ref$metric)
    if (!is.numeric(ref$row_cache)) {
        stop("`ref$row_cache` must be numeric", call. = FALSE)
    }
    ref
}

new_knn_result <- function(index, distance, k, metric, n_ref, n_query, exact = TRUE, backend = "bruteforce") {
    structure(
        list(
        index = index,
        distance = distance,
        k = as.integer(k),
        metric = metric,
        n_ref = n_ref,
        n_query = n_query,
        exact = exact,
        backend = backend
    ),
    class = c("bigknn_knn_result", "bigknn_result")
    )
}

new_radius_result <- function(index, distance, offset, n_match, radius, metric, n_ref, n_query, exact = TRUE, backend = "bruteforce") {
    structure(
        list(
        index = index,
        distance = distance,
        offset = offset,
        n_match = n_match,
        radius = radius,
        metric = metric,
        n_ref = n_ref,
        n_query = n_query,
        exact = exact,
        backend = backend
    ),
    class = c("bigknn_radius_result", "bigknn_result")
    )
}

new_prepared_result <- function(xp_ref,
                                row_cache,
                                metric,
                                block_size,
                                n_ref,
                                n_col,
                                validated,
                                source_descriptor = NULL,
                                cache_path = NULL,
                                plan = NULL) {
    structure(
        list(
            xp_ref = xp_ref,
            row_cache = row_cache,
            metric = metric,
            block_size = as.integer(block_size),
            n_ref = n_ref,
            n_col = n_col,
            exact = TRUE,
            backend = "bruteforce",
            validated = validated,
            source_descriptor = source_descriptor,
            cache_path = cache_path,
            plan = plan
        ),
        class = "bigknn_prepared"
    )
}

as_prepared_reference <- function(x,
                                  metric = NULL,
                                  block_size = knn_default_block_size(),
                                  validate = TRUE,
                                  plan = NULL) {
    if (inherits(x, "bigknn_prepared")) {
        ref <- validate_prepared_reference(x)
        if (!is.null(metric) && !identical(normalize_metric(metric), ref$metric)) {
            stop("Prepared reference metric does not match the requested metric", call. = FALSE)
        }
        return(ref)
    }

    knn_prepare_bigmatrix(
        x = x,
        metric = metric %||% "euclidean",
        block_size = block_size,
        validate = validate,
        plan = plan
    )
}

build_directed_knn_edges <- function(result, include_distance = TRUE) {
    from <- rep(seq_len(result$n_query), each = result$k)
    to <- as.integer(t(result$index))
    keep <- !is.na(to) & to > 0L
    if (include_distance) {
        data.frame(
            from = from[keep],
            to = to[keep],
            distance = as.numeric(t(result$distance))[keep],
            row.names = NULL
        )
    } else {
        data.frame(
            from = from[keep],
            to = to[keep],
            weight = rep.int(1, sum(keep)),
            row.names = NULL
        )
    }
}

symmetrize_knn_edges <- function(edges, symmetrize, value_name) {
    if (nrow(edges) == 0L || identical(symmetrize, "none")) {
        return(edges)
    }

    keys <- paste(edges$from, edges$to, sep = ":")
    if (identical(symmetrize, "mutual")) {
        keep <- paste(edges$to, edges$from, sep = ":") %in% keys
        edges <- edges[keep, , drop = FALSE]
    }

    if (nrow(edges) == 0L) {
        edges$from <- integer(0)
        edges$to <- integer(0)
        edges[[value_name]] <- numeric(0)
        return(edges[, c("from", "to", value_name), drop = FALSE])
    }

    pair_from <- pmin(edges$from, edges$to)
    pair_to <- pmax(edges$from, edges$to)
    aggregated <- stats::aggregate(
        edges[[value_name]],
        by = list(from = pair_from, to = pair_to),
        FUN = if (identical(value_name, "distance")) min else max
    )
    names(aggregated)[3] <- value_name
    aggregated
}

format_graph_output <- function(edges, format, n_vertices, value_name, symmetric) {
    format <- normalize_graph_format(format)

    if (identical(format, "edge_list")) {
        out <- edges[, c("from", "to", value_name), drop = FALSE]
        return(structure(
            out,
            class = c("bigknn_graph_edge_list", class(out)),
            bigknn_graph = list(
                format = format,
                value_name = value_name,
                n_vertices = as.integer(n_vertices),
                symmetric = symmetric
            )
        ))
    }

    x <- if (nrow(edges) == 0L) numeric(0) else edges[[value_name]]
    if (identical(format, "triplet")) {
        return(structure(list(
            i = as.integer(edges$from),
            j = as.integer(edges$to),
            x = as.numeric(x),
            Dim = c(as.integer(n_vertices), as.integer(n_vertices))
        ),
        class = c("bigknn_graph_triplet", "bigknn_graph"),
        value_name = value_name,
        symmetric = symmetric))
    }

    if (!requireNamespace("Matrix", quietly = TRUE)) {
        stop("`Matrix` must be installed to request `format = \"dgCMatrix\"`", call. = FALSE)
    }

    if (symmetric && nrow(edges) > 0L) {
        i <- c(edges$from, edges$to)
        j <- c(edges$to, edges$from)
        x <- c(x, x)
    } else {
        i <- edges$from
        j <- edges$to
    }

    out <- Matrix::sparseMatrix(
        i = as.integer(i),
        j = as.integer(j),
        x = as.numeric(x),
        dims = c(as.integer(n_vertices), as.integer(n_vertices))
    )
    attr(out, "bigknn_graph") <- list(
        format = format,
        value_name = value_name,
        n_vertices = as.integer(n_vertices),
        symmetric = symmetric
    )
    out
}

resolve_metric_argument <- function(x, metric, metric_missing, plan = NULL) {
    if (inherits(x, "bigknn_prepared") && metric_missing) {
        return(NULL)
    }
    resolve_plan_metric(metric, metric_missing, plan)
}

#' Prepare a `bigmemory::big.matrix` reference for repeated exact search
#'
#' @param x A `bigmemory::big.matrix` or an external pointer referencing the
#'   reference matrix.
#' @param metric Distance metric. Supported values are `"euclidean"`,
#'   `"sqeuclidean"`, and `"cosine"`.
#' @param block_size Number of rows to process per query and reference block.
#' @param plan Optional execution plan returned by [knn_plan_bigmatrix()].
#' @param validate Logical flag controlling whether the preparation pass checks
#'   for finite, metric-compatible rows while building the cache.
#' @param cache_path Optional path where a serializable prepared-reference cache
#'   should be written with [saveRDS()].
#'
#' @return An object of class `"bigknn_prepared"` containing the reference
#'   pointer, metric-specific row cache, and metadata reused by later exact
#'   search calls.
#'
#' @export
knn_prepare_bigmatrix <- function(x,
                                  metric = "euclidean",
                                  block_size = knn_default_block_size(),
                                  plan = NULL,
                                  validate = TRUE,
                                  cache_path = NULL) {
    metric <- resolve_plan_metric(metric, missing(metric), plan)
    block_size <- resolve_block_size_with_plan(block_size, plan)
    validate <- normalize_validate(validate)
    xp_ref <- resolve_big_pointer(x, "x")
    source_descriptor <- maybe_describe_bigmatrix(x)

    prepared <- with_plan_execution(plan, .knn_prepare_bigmatrix_impl(
        xp_ref = xp_ref,
        metric_code = metric_code(metric),
        validate = validate
    ))

    prepared <- new_prepared_result(
        xp_ref = xp_ref,
        row_cache = prepared$row_cache,
        metric = metric,
        block_size = block_size,
        n_ref = prepared$n_ref,
        n_col = prepared$n_col,
        validated = validate,
        source_descriptor = source_descriptor,
        plan = plan
    )

    if (!is.null(cache_path)) {
        prepared$cache_path <- save_prepared_cache(prepared, cache_path)
    }
    prepared
}

#' Search a prepared exact reference
#'
#' @param ref A prepared reference returned by [knn_prepare_bigmatrix()].
#' @param query Optional query source. Supply `NULL` for self-search, another
#'   `big.matrix` or external pointer for streamed queries, or a dense numeric
#'   matrix.
#' @param k Number of neighbours to return.
#' @param block_size Number of rows to process per query and reference block.
#' @param plan Optional execution plan returned by [knn_plan_bigmatrix()].
#' @param exclude_self Logical flag controlling whether a query row may return
#'   itself as a neighbour when `query` references the same matrix as the
#'   prepared reference.
#'
#' @return A list with components `index`, `distance`, `k`, `metric`, `n_ref`,
#'   `n_query`, `exact`, and `backend`.
#'
#' @export
knn_search_prepared <- function(ref,
                                query = NULL,
                                k = 10L,
                                block_size = knn_default_block_size(),
                                plan = NULL,
                                exclude_self = is.null(query)) {
    ref <- validate_prepared_reference(ref)
    k <- normalize_k(k)
    block_size <- resolve_block_size_with_plan(block_size, plan %||% ref$plan)
    exclude_self <- normalize_exclude_self(exclude_self)
    query_input <- normalize_query_input(query)

    result <- with_plan_execution(plan %||% ref$plan, .knn_bigmatrix_impl(
        xp_ref = ref$xp_ref,
        ref_cache = ref$row_cache,
        metric_code = metric_code(ref$metric),
        xp_query = query_input$xp,
        query_dense = query_input$dense,
        k = k,
        block_size = block_size,
        exclude_self = exclude_self,
        progress = knn_progress_enabled(plan %||% ref$plan)
    ))

    new_knn_result(
        index = result$index,
        distance = result$distance,
        k = k,
        metric = ref$metric,
        n_ref = result$n_ref,
        n_query = result$n_query
    )
}

#' Stream prepared exact search results into destination `big.matrix` objects
#'
#' @param ref A prepared reference returned by [knn_prepare_bigmatrix()].
#' @param query Optional query source. Supply `NULL` for self-search, another
#'   `big.matrix` or external pointer for streamed queries, or a dense numeric
#'   matrix.
#' @param xpIndex A writable `bigmemory::big.matrix` or external pointer that
#'   receives the 1-based neighbour indices.
#' @param xpDistance Optional writable `bigmemory::big.matrix` or external
#'   pointer that receives the neighbour distances.
#' @param k Number of neighbours to return.
#' @param block_size Number of rows to process per query and reference block.
#' @param plan Optional execution plan returned by [knn_plan_bigmatrix()].
#' @param exclude_self Logical flag controlling whether a query row may return
#'   itself as a neighbour when `query` references the same matrix as the
#'   prepared reference.
#'
#' @return A list with components `index`, `distance`, `k`, `metric`, `n_ref`,
#'   `n_query`, `exact`, and `backend`. The `index` and `distance` entries
#'   reference the supplied destination objects.
#'
#' @export
knn_search_stream_prepared <- function(ref,
                                       query = NULL,
                                       xpIndex,
                                       xpDistance = NULL,
                                       k = 10L,
                                       block_size = knn_default_block_size(),
                                       plan = NULL,
                                       exclude_self = is.null(query)) {
    ref <- validate_prepared_reference(ref)
    k <- normalize_k(k)
    block_size <- resolve_block_size_with_plan(block_size, plan %||% ref$plan)
    exclude_self <- normalize_exclude_self(exclude_self)
    query_input <- normalize_query_input(query)
    xp_index_ptr <- resolve_big_pointer(xpIndex, "xpIndex")
    xp_distance_ptr <- resolve_big_pointer(xpDistance, "xpDistance", allow_null = TRUE)

    result <- with_plan_execution(plan %||% ref$plan, .knn_stream_bigmatrix_impl(
        xp_ref = ref$xp_ref,
        ref_cache = ref$row_cache,
        metric_code = metric_code(ref$metric),
        xp_query = query_input$xp,
        query_dense = query_input$dense,
        xp_index = xp_index_ptr,
        xp_distance = xp_distance_ptr,
        k = k,
        block_size = block_size,
        exclude_self = exclude_self,
        progress = knn_progress_enabled(plan %||% ref$plan)
    ))

    new_knn_result(
        index = xpIndex,
        distance = xpDistance,
        k = k,
        metric = ref$metric,
        n_ref = result$n_ref,
        n_query = result$n_query
    )
}

#' Exact k-nearest neighbours for `bigmemory::big.matrix`
#'
#' @param x A `bigmemory::big.matrix`, an external pointer referencing a
#'   `big.matrix`, or a prepared reference returned by
#'   [knn_prepare_bigmatrix()].
#' @param query Optional query source. Supply `NULL` for self-search, another
#'   `big.matrix` or external pointer for streamed queries, or a dense numeric
#'   matrix.
#' @param k Number of neighbours to return.
#' @param metric Distance metric. Supported values are `"euclidean"`,
#'   `"sqeuclidean"`, and `"cosine"`.
#' @param block_size Number of rows to process per query and reference block.
#' @param plan Optional execution plan returned by [knn_plan_bigmatrix()].
#' @param exclude_self Logical flag controlling whether a query row may return
#'   itself as a neighbour when `query` references the same matrix as `x`.
#'
#' @return A list with components `index`, `distance`, `k`, `metric`, `n_ref`,
#'   `n_query`, `exact`, and `backend`.
#'
#' @export
knn_bigmatrix <- function(x,
                          query = NULL,
                          k = 10L,
                          metric = "euclidean",
                          block_size = knn_default_block_size(),
                          plan = NULL,
                          exclude_self = is.null(query)) {
    ref <- as_prepared_reference(
        x = x,
        metric = resolve_metric_argument(x, metric, missing(metric), plan),
        block_size = block_size,
        validate = TRUE,
        plan = plan
    )

    knn_search_prepared(
        ref = ref,
        query = query,
        k = k,
        block_size = block_size,
        plan = plan,
        exclude_self = exclude_self
    )
}

#' Stream exact k-nearest neighbours into destination `big.matrix` objects
#'
#' @param x A `bigmemory::big.matrix`, an external pointer referencing a
#'   `big.matrix`, or a prepared reference returned by
#'   [knn_prepare_bigmatrix()].
#' @param query Optional query source. Supply `NULL` for self-search, another
#'   `big.matrix` or external pointer for streamed queries, or a dense numeric
#'   matrix.
#' @param xpIndex A writable `bigmemory::big.matrix` or external pointer that
#'   receives the 1-based neighbour indices.
#' @param xpDistance Optional writable `bigmemory::big.matrix` or external
#'   pointer that receives the neighbour distances.
#' @param k Number of neighbours to return.
#' @param metric Distance metric. Supported values are `"euclidean"`,
#'   `"sqeuclidean"`, and `"cosine"`.
#' @param block_size Number of rows to process per query and reference block.
#' @param plan Optional execution plan returned by [knn_plan_bigmatrix()].
#' @param exclude_self Logical flag controlling whether a query row may return
#'   itself as a neighbour when `query` references the same matrix as `x`.
#'
#' @return A list with components `index`, `distance`, `k`, `metric`, `n_ref`,
#'   `n_query`, `exact`, and `backend`. The `index` and `distance` entries
#'   reference the supplied destination objects.
#'
#' @export
knn_stream_bigmatrix <- function(x,
                                 query = NULL,
                                 xpIndex,
                                 xpDistance = NULL,
                                 k = 10L,
                                 metric = "euclidean",
                                 block_size = knn_default_block_size(),
                                 plan = NULL,
                                 exclude_self = is.null(query)) {
    ref <- as_prepared_reference(
        x = x,
        metric = resolve_metric_argument(x, metric, missing(metric), plan),
        block_size = block_size,
        validate = TRUE,
        plan = plan
    )

    knn_search_stream_prepared(
        ref = ref,
        query = query,
        xpIndex = xpIndex,
        xpDistance = xpDistance,
        k = k,
        block_size = block_size,
        plan = plan,
        exclude_self = exclude_self
    )
}

#' Count neighbours within a fixed radius
#'
#' @param x A `bigmemory::big.matrix`, an external pointer referencing a
#'   `big.matrix`, or a prepared reference returned by
#'   [knn_prepare_bigmatrix()].
#' @param query Optional query source. Supply `NULL` for self-search, another
#'   `big.matrix` or external pointer for streamed queries, or a dense numeric
#'   matrix.
#' @param radius Distance threshold for including a neighbour.
#' @param metric Distance metric. Supported values are `"euclidean"`,
#'   `"sqeuclidean"`, and `"cosine"`.
#' @param block_size Number of rows to process per query and reference block.
#' @param plan Optional execution plan returned by [knn_plan_bigmatrix()].
#' @param exclude_self Logical flag controlling whether a query row may return
#'   itself as a neighbour when `query` references the same matrix as `x`.
#'
#' @return An integer vector with one count per query row.
#'
#' @export
count_within_radius_bigmatrix <- function(x,
                                          query = NULL,
                                          radius,
                                          metric = "euclidean",
                                          block_size = knn_default_block_size(),
                                          plan = NULL,
                                          exclude_self = is.null(query)) {
    radius <- normalize_radius(radius)
    block_size <- resolve_block_size_with_plan(block_size, plan)
    exclude_self <- normalize_exclude_self(exclude_self)
    ref <- as_prepared_reference(
        x = x,
        metric = resolve_metric_argument(x, metric, missing(metric), plan),
        block_size = block_size,
        validate = TRUE,
        plan = plan
    )
    query_input <- normalize_query_input(query)

    with_plan_execution(plan %||% ref$plan, .count_within_radius_impl(
        xp_ref = ref$xp_ref,
        ref_cache = ref$row_cache,
        metric_code = metric_code(ref$metric),
        xp_query = query_input$xp,
        query_dense = query_input$dense,
        radius = radius,
        block_size = block_size,
        exclude_self = exclude_self,
        progress = knn_progress_enabled(plan %||% ref$plan)
    ))
}

#' Exact radius search for `bigmemory::big.matrix`
#'
#' @param x A `bigmemory::big.matrix`, an external pointer referencing a
#'   `big.matrix`, or a prepared reference returned by
#'   [knn_prepare_bigmatrix()].
#' @param query Optional query source. Supply `NULL` for self-search, another
#'   `big.matrix` or external pointer for streamed queries, or a dense numeric
#'   matrix.
#' @param radius Distance threshold for including a neighbour.
#' @param metric Distance metric. Supported values are `"euclidean"`,
#'   `"sqeuclidean"`, and `"cosine"`.
#' @param block_size Number of rows to process per query and reference block.
#' @param plan Optional execution plan returned by [knn_plan_bigmatrix()].
#' @param exclude_self Logical flag controlling whether a query row may return
#'   itself as a neighbour when `query` references the same matrix as `x`.
#' @param sort Logical flag controlling whether each query's matches are sorted
#'   by distance and then by index.
#'
#' @return A list with components `index`, `distance`, `offset`, `n_match`,
#'   `radius`, `metric`, `n_ref`, `n_query`, `exact`, and `backend`.
#'
#' @export
radius_bigmatrix <- function(x,
                             query = NULL,
                             radius,
                             metric = "euclidean",
                             block_size = knn_default_block_size(),
                             plan = NULL,
                             exclude_self = is.null(query),
                             sort = TRUE) {
    radius <- normalize_radius(radius)
    block_size <- resolve_block_size_with_plan(block_size, plan)
    exclude_self <- normalize_exclude_self(exclude_self)
    sort <- normalize_sort(sort)
    ref <- as_prepared_reference(
        x = x,
        metric = resolve_metric_argument(x, metric, missing(metric), plan),
        block_size = block_size,
        validate = TRUE,
        plan = plan
    )
    query_input <- normalize_query_input(query)

    result <- with_plan_execution(plan %||% ref$plan, .radius_bigmatrix_impl(
        xp_ref = ref$xp_ref,
        ref_cache = ref$row_cache,
        metric_code = metric_code(ref$metric),
        xp_query = query_input$xp,
        query_dense = query_input$dense,
        radius = radius,
        block_size = block_size,
        exclude_self = exclude_self,
        sort = sort,
        progress = knn_progress_enabled(plan %||% ref$plan)
    ))

    new_radius_result(
        index = result$index,
        distance = result$distance,
        offset = result$offset,
        n_match = result$n_match,
        radius = radius,
        metric = ref$metric,
        n_ref = result$n_ref,
        n_query = result$n_query
    )
}

#' Stream exact radius-search results into destination `big.matrix` objects
#'
#' @param x A `bigmemory::big.matrix`, an external pointer referencing a
#'   `big.matrix`, or a prepared reference returned by
#'   [knn_prepare_bigmatrix()].
#' @param query Optional query source. Supply `NULL` for self-search, another
#'   `big.matrix` or external pointer for streamed queries, or a dense numeric
#'   matrix.
#' @param xpIndex A writable single-column `bigmemory::big.matrix` or external
#'   pointer that receives flattened 1-based neighbour indices.
#' @param xpDistance Optional writable single-column `bigmemory::big.matrix` or
#'   external pointer that receives flattened neighbour distances.
#' @param xpOffset A writable single-column `bigmemory::big.matrix` or external
#'   pointer that receives 1-based offsets into the flattened match vectors.
#' @param radius Distance threshold for including a neighbour.
#' @param metric Distance metric. Supported values are `"euclidean"`,
#'   `"sqeuclidean"`, and `"cosine"`.
#' @param block_size Number of rows to process per query and reference block.
#' @param plan Optional execution plan returned by [knn_plan_bigmatrix()].
#' @param exclude_self Logical flag controlling whether a query row may return
#'   itself as a neighbour when `query` references the same matrix as `x`.
#' @param sort Logical flag controlling whether each query's matches are sorted
#'   by distance and then by index.
#'
#' @return A list with components `index`, `distance`, `offset`, `n_match`,
#'   `radius`, `metric`, `n_ref`, `n_query`, `exact`, and `backend`. The
#'   `index`, `distance`, and `offset` entries reference the supplied
#'   destination objects.
#'
#' @export
radius_stream_bigmatrix <- function(x,
                                    query = NULL,
                                    xpIndex,
                                    xpDistance = NULL,
                                    xpOffset,
                                    radius,
                                    metric = "euclidean",
                                    block_size = knn_default_block_size(),
                                    plan = NULL,
                                    exclude_self = is.null(query),
                                    sort = TRUE) {
    radius <- normalize_radius(radius)
    block_size <- resolve_block_size_with_plan(block_size, plan)
    exclude_self <- normalize_exclude_self(exclude_self)
    sort <- normalize_sort(sort)
    ref <- as_prepared_reference(
        x = x,
        metric = resolve_metric_argument(x, metric, missing(metric), plan),
        block_size = block_size,
        validate = TRUE,
        plan = plan
    )
    query_input <- normalize_query_input(query)
    xp_index_ptr <- resolve_big_pointer(xpIndex, "xpIndex")
    xp_distance_ptr <- resolve_big_pointer(xpDistance, "xpDistance", allow_null = TRUE)
    xp_offset_ptr <- resolve_big_pointer(xpOffset, "xpOffset")

    result <- with_plan_execution(plan %||% ref$plan, .radius_stream_bigmatrix_impl(
        xp_ref = ref$xp_ref,
        ref_cache = ref$row_cache,
        metric_code = metric_code(ref$metric),
        xp_query = query_input$xp,
        query_dense = query_input$dense,
        xp_index = xp_index_ptr,
        xp_distance = xp_distance_ptr,
        xp_offset = xp_offset_ptr,
        radius = radius,
        block_size = block_size,
        exclude_self = exclude_self,
        sort = sort,
        progress = knn_progress_enabled(plan %||% ref$plan)
    ))

    new_radius_result(
        index = xpIndex,
        distance = xpDistance,
        offset = xpOffset,
        n_match = result$n_match,
        radius = radius,
        metric = ref$metric,
        n_ref = result$n_ref,
        n_query = result$n_query
    )
}

#' Build an exact kNN graph from a `bigmemory::big.matrix`
#'
#' @param x A `bigmemory::big.matrix`, an external pointer referencing a
#'   `big.matrix`, or a prepared reference returned by
#'   [knn_prepare_bigmatrix()].
#' @param k Number of neighbours per row.
#' @param metric Distance metric. Supported values are `"euclidean"`,
#'   `"sqeuclidean"`, and `"cosine"`.
#' @param block_size Number of rows to process per query and reference block.
#' @param plan Optional execution plan returned by [knn_plan_bigmatrix()].
#' @param include_distance Logical flag controlling whether kNN graph edges
#'   store distances or unit weights.
#' @param format Output format. One of `"edge_list"`, `"triplet"`, or
#'   `"dgCMatrix"`.
#' @param symmetrize How directed kNN edges should be combined. One of
#'   `"none"`, `"union"`, or `"mutual"`.
#' @param exclude_self Logical flag controlling whether self loops are
#'   suppressed in the directed kNN graph.
#'
#' @return An edge list, a triplet list, or a `Matrix::dgCMatrix`, depending on
#'   the requested `format`.
#'
#' @export
knn_graph_bigmatrix <- function(x,
                                k = 10L,
                                metric = "euclidean",
                                block_size = knn_default_block_size(),
                                plan = NULL,
                                include_distance = TRUE,
                                format = c("edge_list", "triplet", "dgCMatrix"),
                                symmetrize = c("none", "union", "mutual"),
                                exclude_self = TRUE) {
    k <- normalize_k(k)
    block_size <- resolve_block_size_with_plan(block_size, plan)
    include_distance <- normalize_include_distance(include_distance)
    format <- normalize_graph_format(format)
    symmetrize <- normalize_symmetrize(symmetrize)
    exclude_self <- normalize_exclude_self(exclude_self)
    ref <- as_prepared_reference(
        x = x,
        metric = resolve_metric_argument(x, metric, missing(metric), plan),
        block_size = block_size,
        validate = TRUE,
        plan = plan
    )

    result <- knn_search_prepared(
        ref = ref,
        k = k,
        block_size = block_size,
        plan = plan,
        exclude_self = exclude_self
    )

    value_name <- if (include_distance) "distance" else "weight"
    edges <- build_directed_knn_edges(result, include_distance = include_distance)
    edges <- symmetrize_knn_edges(edges, symmetrize, value_name)
    format_graph_output(
        edges = edges,
        format = format,
        n_vertices = result$n_query,
        value_name = value_name,
        symmetric = !identical(symmetrize, "none")
    )
}

#' Build an exact mutual kNN graph from a `bigmemory::big.matrix`
#'
#' @param x A `bigmemory::big.matrix`, an external pointer referencing a
#'   `big.matrix`, or a prepared reference returned by
#'   [knn_prepare_bigmatrix()].
#' @param k Number of neighbours per row.
#' @param metric Distance metric. Supported values are `"euclidean"`,
#'   `"sqeuclidean"`, and `"cosine"`.
#' @param block_size Number of rows to process per query and reference block.
#' @param plan Optional execution plan returned by [knn_plan_bigmatrix()].
#' @param include_distance Logical flag controlling whether graph edges store
#'   distances or unit weights.
#' @param format Output format. One of `"edge_list"`, `"triplet"`, or
#'   `"dgCMatrix"`.
#'
#' @return An edge list, a triplet list, or a `Matrix::dgCMatrix`, depending on
#'   the requested `format`.
#'
#' @export
mutual_knn_graph_bigmatrix <- function(x,
                                       k = 10L,
                                       metric = "euclidean",
                                       block_size = knn_default_block_size(),
                                       plan = NULL,
                                       include_distance = TRUE,
                                       format = c("edge_list", "triplet", "dgCMatrix")) {
    knn_graph_bigmatrix(
        x = x,
        k = k,
        metric = metric,
        block_size = block_size,
        plan = plan,
        include_distance = include_distance,
        format = format,
        symmetrize = "mutual",
        exclude_self = TRUE
    )
}

#' Build an exact shared-nearest-neighbour graph from a `bigmemory::big.matrix`
#'
#' @param x A `bigmemory::big.matrix`, an external pointer referencing a
#'   `big.matrix`, or a prepared reference returned by
#'   [knn_prepare_bigmatrix()].
#' @param k Number of neighbours per row in the underlying exact kNN search.
#' @param metric Distance metric. Supported values are `"euclidean"`,
#'   `"sqeuclidean"`, and `"cosine"`.
#' @param block_size Number of rows to process per query and reference block.
#' @param plan Optional execution plan returned by [knn_plan_bigmatrix()].
#' @param weight Shared-nearest-neighbour weight definition. One of `"count"`
#'   or `"jaccard"`.
#' @param format Output format. One of `"edge_list"`, `"triplet"`, or
#'   `"dgCMatrix"`.
#'
#' @return An edge list, a triplet list, or a `Matrix::dgCMatrix`, depending on
#'   the requested `format`.
#'
#' @export
snn_graph_bigmatrix <- function(x,
                                k = 10L,
                                metric = "euclidean",
                                block_size = knn_default_block_size(),
                                plan = NULL,
                                weight = c("count", "jaccard"),
                                format = c("edge_list", "triplet", "dgCMatrix")) {
    k <- normalize_k(k)
    block_size <- resolve_block_size_with_plan(block_size, plan)
    weight <- normalize_weight(weight)
    format <- normalize_graph_format(format)
    ref <- as_prepared_reference(
        x = x,
        metric = resolve_metric_argument(x, metric, missing(metric), plan),
        block_size = block_size,
        validate = TRUE,
        plan = plan
    )

    result <- knn_search_prepared(
        ref = ref,
        k = k,
        block_size = block_size,
        plan = plan,
        exclude_self = TRUE
    )

    neighbour_sets <- lapply(seq_len(result$n_query), function(i) as.integer(result$index[i, ]))
    directed <- build_directed_knn_edges(result, include_distance = FALSE)
    pairs <- unique(data.frame(
        from = pmin(directed$from, directed$to),
        to = pmax(directed$from, directed$to),
        row.names = NULL
    ))
    pairs <- pairs[pairs$from != pairs$to, , drop = FALSE]

    if (nrow(pairs) == 0L) {
        pairs$weight <- numeric(0)
        return(format_graph_output(
            edges = pairs,
            format = format,
            n_vertices = result$n_query,
            value_name = "weight",
            symmetric = TRUE
        ))
    }

    weights <- numeric(nrow(pairs))
    for (idx in seq_len(nrow(pairs))) {
        left <- neighbour_sets[[pairs$from[idx]]]
        right <- neighbour_sets[[pairs$to[idx]]]
        shared <- length(intersect(left, right))
        if (identical(weight, "count")) {
            weights[idx] <- shared
        } else {
            union_size <- length(union(left, right))
            weights[idx] <- if (union_size == 0L) 0 else shared / union_size
        }
    }

    pairs$weight <- weights
    pairs <- pairs[pairs$weight > 0, , drop = FALSE]
    format_graph_output(
        edges = pairs,
        format = format,
        n_vertices = result$n_query,
        value_name = "weight",
        symmetric = TRUE
    )
}
