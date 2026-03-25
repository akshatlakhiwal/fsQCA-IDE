#!/usr/bin/env Rscript
# build_truth_table.R - Build truth table only (no minimization). For fsQCA flow: show table with n, incl, PRI, etc.
# Usage: Rscript engine/build_truth_table.R <path_to_spec.json>
# Writes: <run_dir>/truth_table.csv, <run_dir>/tt_meta.json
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

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 1) stop("Usage: Rscript build_truth_table.R <path_to_spec.json>")

spec_path <- args[1]
run_dir <- dirname(normalizePath(spec_path))
log_file <- file.path(run_dir, "logs.txt")

log_message("=== Build Truth Table (no minimization) ===", log_file)
log_message(paste("Spec file:", spec_path), log_file)

spec <- tryCatch(fromJSON(spec_path), error = function(e) stop(paste("Error reading spec:", e$message)))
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

outcome_arg <- if (isTRUE(spec$negate_outcome)) paste0("~", outcome_col) else outcome_col

tt_params <- spec$truth_table
tt <- QCA::truthTable(
  data = data,
  outcome = outcome_arg,
  conditions = spec$conditions,
  incl.cut = tt_params$incl_cut,
  n.cut = tt_params$n_cut,
  pri.cut = if ("pri_cut" %in% names(tt_params)) tt_params$pri_cut else 0,
  show.cases = TRUE,
  complete = if ("include_remainders" %in% names(tt_params) && isTRUE(tt_params$include_remainders)) TRUE else FALSE
)
log_message(paste("Truth table created:", nrow(tt$tt), "configurations"), log_file)

tt_df <- tt$tt
if (!is.null(tt$cases) && length(tt$cases) > 0) {
  cases_flat <- sapply(tt$cases, function(x) paste(x, collapse = "; "))
  if (length(cases_flat) == nrow(tt_df)) {
    tt_df$cases <- cases_flat
  }
}
safe_write_csv(tt_df, file.path(run_dir, "truth_table.csv"), log_file)

meta <- list(
  outcome = outcome_col,
  conditions = spec$conditions,
  negate_outcome = isTRUE(spec$negate_outcome),
  n_configurations = nrow(tt_df),
  success = TRUE
)
safe_write_json(meta, file.path(run_dir, "tt_meta.json"), log_file)
log_message("=== Truth table build complete ===", log_file)
