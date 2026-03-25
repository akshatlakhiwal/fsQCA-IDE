# minimization.R - QCA minimization (complex, parsimonious, intermediate)

run_complex_solution <- function(tt, log_file) {
  log_message("Running complex (conservative) solution", log_file)
  result <- QCA::minimize(tt, details = TRUE)
  log_message("Complex solution complete", log_file)
  return(result)
}

run_parsimonious_solution <- function(tt, log_file) {
  log_message("Running parsimonious solution", log_file)
  result <- QCA::minimize(tt, include = "?", details = TRUE)
  log_message("Parsimonious solution complete", log_file)
  return(result)
}

run_intermediate_solution <- function(tt, dir_exp, log_file) {
  log_message("Running intermediate solution", log_file)
  dir_exp_vec <- NULL
  if (!is.null(dir_exp)) {
    if ("present" %in% names(dir_exp) && length(dir_exp$present) > 0) {
      dir_exp_vec <- c(dir_exp_vec, gsub("^~", "", dir_exp$present))
    }
    if ("absent" %in% names(dir_exp) && length(dir_exp$absent) > 0) {
      if (is.null(dir_exp_vec)) dir_exp_vec <- character(0)
      dir_exp_vec <- c(dir_exp_vec, paste0("~", gsub("^~", "", dir_exp$absent)))
    } else if (!is.null(dir_exp_vec) && length(dir_exp_vec) > 0) {
      dir_exp_vec <- dir_exp$present
    }
  }
  if (!is.null(dir_exp_vec) && length(dir_exp_vec) > 0) {
    result <- QCA::minimize(tt, include = "?", dir.exp = dir_exp_vec, details = TRUE)
  } else {
    result <- QCA::minimize(tt, include = "?", details = TRUE)
  }
  log_message("Intermediate solution complete", log_file)
  return(result)
}

# Pick first matching column name (QCA may use different names across versions)
pick_col <- function(candidates, cn) {
  for (c in candidates) if (c %in% cn) return(c)
  NULL
}

extract_fit_metrics <- function(min_result, data = NULL, outcome = NULL) {
  ic <- get_ic_matrix_or_pof(min_result, data = data, outcome = outcome)
  if (is.null(ic) || nrow(ic) == 0) {
    return(list(overall_consistency = NA_real_, overall_coverage = NA_real_, n_solution_terms = 0))
  }
  cn <- colnames(ic)
  rn <- rownames(ic)
  get_one <- function(v, col_name) {
    if (is.null(col_name) || is.null(names(v)) || !col_name %in% names(v)) return(NA_real_)
    as.numeric(v[col_name])
  }
  # Overall solution row: "S" (QCA standard) or last row
  overall_row <- NULL
  if (is.character(rn) && "S" %in% rn) {
    overall_row <- ic["S", , drop = TRUE]
  } else if (nrow(ic) >= 1) {
    overall_row <- ic[nrow(ic), , drop = TRUE]
  }
  if (!is.null(overall_row) && length(overall_row) > 0) {
    col_incl <- pick_col(c("incl", "inclS", "consistency", "incl"), cn)
    col_covr <- pick_col(c("cov.r", "covS", "raw", "raw.coverage", "CR"), cn)
    return(list(
      overall_consistency = get_one(overall_row, col_incl),
      overall_coverage = get_one(overall_row, col_covr),
      n_solution_terms = if ("S" %in% rn) nrow(ic) - 1 else nrow(ic)
    ))
  }
  return(list(overall_consistency = NA_real_, overall_coverage = NA_real_, n_solution_terms = length(min_result$solution)))
}
