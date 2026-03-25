#!/usr/bin/env Rscript
# run_qca.R - Main QCA engine. Run from project root (fsQCA folder).
# Usage: Rscript engine/run_qca.R <path_to_spec.json>
# Aligns getwd() to the repo root from this file's path so the clone can live anywhere.

invisible(local({
  a <- commandArgs(trailingOnly = FALSE)
  i <- grep("^--file=", a)
  if (length(i) < 1) {
    return(NULL)
  }
  sp <- sub("^--file=", "", a[i[1]])
  sp <- gsub("^[\"']|[\"']$", "", sp)
  if (!nzchar(sp) || !file.exists(sp)) {
    return(NULL)
  }
  eng <- dirname(normalizePath(sp, winslash = "/"))
  if (basename(eng) == "engine") {
    setwd(dirname(eng))
  }
  NULL
}))

suppressPackageStartupMessages({
  library(QCA)
  library(jsonlite)
})

project_root <- getwd()
source("engine/helpers.R")
source("engine/calibration.R")
source("engine/minimization.R")

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 1) stop("Usage: Rscript run_qca.R <path_to_spec.json>")

spec_path <- args[1]
run_dir <- dirname(normalizePath(spec_path))
log_file <- file.path(run_dir, "logs.txt")

log_message("=== QCA Engine Started ===", log_file)
log_message(paste("Spec file:", spec_path), log_file)
log_message(paste("Run directory:", run_dir), log_file)

spec <- tryCatch(fromJSON(spec_path), error = function(e) stop(paste("Error reading spec.json:", e$message)))

log_message("Validating spec", log_file)
tryCatch(validate_spec(spec), error = function(e) { log_message(paste("Validation failed:", e$message), log_file); stop(e) })

dataset_path <- spec$dataset
if (!file.exists(dataset_path)) dataset_path <- file.path(project_root, spec$dataset)
if (!file.exists(dataset_path)) stop(paste("Dataset file not found:", spec$dataset))
spec$dataset <- dataset_path

data <- safe_read_csv(spec$dataset, log_file)
outcome_col <- spec$outcome
required_cols <- c(outcome_col, spec$conditions)
check_columns(data, required_cols, log_file)

calibration_enabled <- isTRUE(
  "calibration" %in% names(spec) && is.list(spec$calibration) && isTRUE(spec$calibration$enabled)
)
if (calibration_enabled) {
  data <- apply_calibration(data, spec, log_file)
}
negated <- if ("negated" %in% names(spec)) spec$negated else NULL
data <- apply_negation(data, negated, log_file)

# Outcome negation: analyse ~Y instead of Y
outcome_arg <- if (isTRUE(spec$negate_outcome)) paste0("~", outcome_col) else outcome_col

log_message("Building truth table", log_file)
tt_params <- spec$truth_table
incl_cut <- as.numeric(tt_params$incl_cut)
n_cut <- as.integer(tt_params$n_cut)
pri_cut <- if ("pri_cut" %in% names(tt_params)) as.numeric(tt_params$pri_cut) else 0
include_remainders <- isTRUE(tt_params$include_remainders)
log_message(paste("Truth table params: incl.cut =", incl_cut, ", n.cut =", n_cut, ", pri.cut =", pri_cut, ", complete =", include_remainders), log_file)
tt <- QCA::truthTable(
  data = data,
  outcome = outcome_arg,
  conditions = spec$conditions,
  incl.cut = incl_cut,
  n.cut = n_cut,
  pri.cut = pri_cut,
  show.cases = TRUE,
  complete = include_remainders
)
log_message(paste("Truth table created:", nrow(tt$tt), "configurations"), log_file)
# Diagnose OUT column so we can see why minimization might fail
out_col <- as.character(tt$tt[, "OUT", drop = TRUE])
n1 <- sum(out_col == "1", na.rm = TRUE)
n0 <- sum(out_col == "0", na.rm = TRUE)
nq <- sum(out_col == "?", na.rm = TRUE)
nc <- sum(out_col == "C", na.rm = TRUE)
log_message(paste("Truth table OUT counts: 1 =", n1, ", 0 =", n0, ", ? =", nq, ", C =", nc), log_file)
if (n1 == 0 && pri_cut > 0) {
  log_message(paste("No positive (OUT=1) configurations. With pri.cut =", pri_cut, "rows need both high consistency AND PRI >= pri.cut. Try setting PRI cutoff to 0 in Parameters."), log_file)
}

tt_df <- tt$tt
if (!is.null(tt$cases) && length(tt$cases) > 0) {
  cases_flat <- sapply(tt$cases, function(x) paste(x, collapse = "; "))
  if (length(cases_flat) == nrow(tt_df)) {
    tt_df$cases <- cases_flat
  }
}
safe_write_csv(tt_df, file.path(run_dir, "truth_table.csv"), log_file)

results <- list(success = TRUE, run_dir = run_dir, spec_path = spec_path, outputs = list(), summary = list(), error = NULL)
results$diagnostics <- list(
  truth_table_out_counts = list("1" = n1, "0" = n0, "?" = nq, "C" = nc),
  minimization_errors = list(),
  hint = if (n1 == 0 && pri_cut > 0) paste0("No OUT=1 rows. PRI cutoff is ", pri_cut, ". Set PRI cutoff to 0 in Parameters so outcome is coded by consistency only.") else NULL
)
fit_metrics_all <- list()
solutions_for_display <- list(
  outcome = outcome_col,
  negate_outcome = isTRUE(spec$negate_outcome),
  conditions = spec$conditions,
  complex = NULL,
  parsimonious = NULL,
  intermediate = NULL
)
solution_type <- if ("solution_type" %in% names(spec)) spec$solution_type else "all"
run_all <- solution_type == "all"

# Helper: empty solution block for display when minimization fails
empty_solution_block <- function(msg) {
  list(terms = list(), overall_consistency = NA_real_, overall_coverage = NA_real_, message = msg)
}

if (run_all || solution_type == "complex") {
  tryCatch({
    complex_sol <- run_complex_solution(tt, log_file)
    safe_write_csv(format_solution_table(complex_sol, "complex", data = data, outcome = outcome_arg), file.path(run_dir, "complex.csv"), log_file)
    results$outputs$complex <- "complex.csv"
    fit_metrics_all$complex <- extract_fit_metrics(complex_sol, data = data, outcome = outcome_arg)
    solutions_for_display$complex <- extract_solution_for_json(complex_sol, spec$conditions, data = data, outcome = outcome_arg)
  }, error = function(e) {
    log_message(paste("Error in complex solution:", e$message), log_file)
    warning("Complex solution failed")
    solutions_for_display$complex <<- empty_solution_block(e$message)
    results$diagnostics$minimization_errors$complex <<- e$message
  })
}

if (run_all || solution_type == "parsimonious" || solution_type == "all") {
  tryCatch({
    parsimonious_sol <- run_parsimonious_solution(tt, log_file)
    safe_write_csv(format_solution_table(parsimonious_sol, "parsimonious", data = data, outcome = outcome_arg), file.path(run_dir, "parsimonious.csv"), log_file)
    results$outputs$parsimonious <- "parsimonious.csv"
    fit_metrics_all$parsimonious <- extract_fit_metrics(parsimonious_sol, data = data, outcome = outcome_arg)
    solutions_for_display$parsimonious <- extract_solution_for_json(parsimonious_sol, spec$conditions, data = data, outcome = outcome_arg)
    if (!is.null(fit_metrics_all$parsimonious)) {
      results$summary$parsimonious_terms <- fit_metrics_all$parsimonious$n_solution_terms
      results$summary$overall_consistency <- fit_metrics_all$parsimonious$overall_consistency
      results$summary$overall_coverage <- fit_metrics_all$parsimonious$overall_coverage
    }
    # Fallback: if fit metrics had NA, fill from solutions_for_display (same source as terms)
    if (is.null(results$summary$overall_consistency) || is.na(results$summary$overall_consistency)) {
      results$summary$overall_consistency <- solutions_for_display$parsimonious$overall_consistency
    }
    if (is.null(results$summary$overall_coverage) || is.na(results$summary$overall_coverage)) {
      results$summary$overall_coverage <- solutions_for_display$parsimonious$overall_coverage
    }
  }, error = function(e) {
    log_message(paste("Error in parsimonious solution:", e$message), log_file)
    solutions_for_display$parsimonious <<- empty_solution_block(e$message)
    results$summary$parsimonious_terms <<- 0
    results$summary$overall_consistency <<- NA
    results$summary$overall_coverage <<- NA
    results$diagnostics$minimization_errors$parsimonious <<- e$message
  })
}

if (run_all || solution_type == "intermediate") {
  dir_exp <- if ("directional_expectations" %in% names(spec)) spec$directional_expectations else NULL
  tryCatch({
    intermediate_sol <- run_intermediate_solution(tt, dir_exp, log_file)
    safe_write_csv(format_solution_table(intermediate_sol, "intermediate", data = data, outcome = outcome_arg), file.path(run_dir, "intermediate.csv"), log_file)
    results$outputs$intermediate <- "intermediate.csv"
    fit_metrics_all$intermediate <- extract_fit_metrics(intermediate_sol, data = data, outcome = outcome_arg)
    solutions_for_display$intermediate <- extract_solution_for_json(intermediate_sol, spec$conditions, data = data, outcome = outcome_arg)
  }, error = function(e) {
    log_message(paste("Error in intermediate solution:", e$message), log_file)
    warning("Intermediate solution failed")
    solutions_for_display$intermediate <<- empty_solution_block(e$message)
    results$diagnostics$minimization_errors$intermediate <<- e$message
  })
}

safe_write_json(fit_metrics_all, file.path(run_dir, "fit_metrics.json"), log_file)
safe_write_json(solutions_for_display, file.path(run_dir, "solutions.json"), log_file)
results$outputs$fit_metrics <- "fit_metrics.json"
results$outputs$solutions <- "solutions.json"
results$outputs$truth_table <- "truth_table.csv"
safe_write_json(results, file.path(run_dir, "results.json"), log_file)
log_message("=== QCA Engine Completed Successfully ===", log_file)
