#' bigKNN: Exact Search and Graph Construction for bigmemory Matrices
#'
#' Exact nearest-neighbour and radius-search routines for
#' [`bigmemory::big.matrix`] references, with in-memory results, streamed
#' writes into destination `big.matrix` objects, prepared references for
#' repeated queries, and exact graph builders.
#'
#' Package options:
#' - `bigKNN.block_size`: default number of rows processed per query/reference
#'   block. Defaults to `1024L`.
#' - `bigKNN.progress`: logical flag controlling simple progress messages while
#'   computing neighbours. Defaults to `FALSE`.
#'
#' @keywords internal
#' @importFrom Rcpp evalCpp
#' @useDynLib bigKNN, .registration = TRUE
"_PACKAGE"
