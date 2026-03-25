# helpers.R - Utility functions for QCA engine

log_message <- function(msg, log_file) {
  timestamp <- format(Sys.time(), "%Y-%m-%d %H:%M:%S")
  log_line <- paste0("[", timestamp, "] ", msg, "\n")
  cat(log_line, file = log_file, append = TRUE)
  cat(log_line)
}

validate_spec <- function(spec) {
  errors <- c()
  required <- c("dataset", "outcome", "conditions")
  for (field in required) {
    if (!field %in% names(spec)) {
      errors <- c(errors, paste("Missing required field:", field))
    }
  }
  if ("dataset" %in% names(spec)) {
    if (!file.exists(spec$dataset)) {
      errors <- c(errors, paste("Dataset file not found:", spec$dataset))
    }
  }
  if ("conditions" %in% names(spec)) {
    if (!is.character(spec$conditions) || length(spec$conditions) == 0) {
      errors <- c(errors, "conditions must be a non-empty character vector")
    }
  }
  if ("truth_table" %in% names(spec)) {
    tt <- spec$truth_table
    if ("incl_cut" %in% names(tt) && (!is.numeric(tt$incl_cut) || tt$incl_cut < 0 || tt$incl_cut > 1)) {
      errors <- c(errors, "incl_cut must be between 0 and 1")
    }
    if ("n_cut" %in% names(tt) && (!is.numeric(tt$n_cut) || tt$n_cut < 0)) {
      errors <- c(errors, "n_cut must be >= 0")
    }
    if ("pri_cut" %in% names(tt) && (!is.numeric(tt$pri_cut) || tt$pri_cut < 0 || tt$pri_cut > 1)) {
      errors <- c(errors, "pri_cut must be between 0 and 1")
    }
  }
  if (length(errors) > 0) {
    stop(paste("Spec validation errors:\n", paste(errors, collapse = "\n")))
  }
  return(TRUE)
}

safe_read_csv <- function(path, log_file) {
  log_message(paste("Reading dataset:", path), log_file)
  if (!file.exists(path)) stop(paste("Dataset file not found:", path))
  data <- tryCatch(read.csv(path, stringsAsFactors = FALSE), error = function(e) stop(paste("Error reading CSV:", e$message)))
  log_message(paste("Dataset loaded:", nrow(data), "rows,", ncol(data), "columns"), log_file)
  return(data)
}

check_columns <- function(data, cols, log_file) {
  missing <- setdiff(cols, names(data))
  if (length(missing) > 0) stop(paste("Missing columns in dataset:", paste(missing, collapse = ", ")))
  log_message(paste("Verified columns exist:", paste(cols, collapse = ", ")), log_file)
}

safe_write_csv <- function(data, path, log_file) {
  log_message(paste("Writing CSV:", path), log_file)
  if (!is.data.frame(data)) data <- as.data.frame(data, stringsAsFactors = FALSE)
  rownames(data) <- NULL
  tryCatch(write.csv(data, path, row.names = FALSE, na = ""), error = function(e) stop(paste("Error writing CSV:", e$message)))
}

safe_write_json <- function(obj, path, log_file) {
  log_message(paste("Writing JSON:", path), log_file)
  json_str <- jsonlite::toJSON(obj, pretty = TRUE, auto_unbox = TRUE)
  tryCatch(writeLines(json_str, path), error = function(e) stop(paste("Error writing JSON:", e$message)))
}

# QCA can return IC as a list of matrices (one per solution); take first
get_ic_matrix <- function(min_result) {
  ic <- min_result$IC
  if (is.null(ic)) return(NULL)
  if (is.list(ic) && length(ic) > 0 && !is.matrix(ic) && !is.data.frame(ic)) ic <- ic[[1]]
  if (is.null(ic) || (!is.matrix(ic) && !is.data.frame(ic))) return(NULL)
  ic
}

# Check if matrix has raw and unique coverage columns (any known name)
ic_has_coverage <- function(ic) {
  if (is.null(ic) || !is.matrix(ic) && !is.data.frame(ic)) return(FALSE)
  cn <- colnames(ic)
  if (is.null(cn)) return(FALSE)
  cov_r <- any(c("cov.r", "covS", "raw", "raw.coverage", "CR") %in% cn)
  cov_u <- any(c("cov.u", "unique", "unique.coverage", "CU", "covU") %in% cn)
  cov_r || cov_u
}

# Get inclusion/coverage matrix: use IC if it has coverage; else compute via pof(pims, outcome, data)
get_ic_matrix_or_pof <- function(min_result, data = NULL, outcome = NULL) {
  ic <- get_ic_matrix(min_result)
  if (ic_has_coverage(ic)) return(ic)
  if (is.null(data) || is.null(outcome) || is.null(min_result$pims)) return(ic)
  tryCatch({
    pof_result <- QCA::pof(
      setms = min_result$pims,
      outcome = outcome,
      data = data,
      relation = "suf"
    )
    if (!is.null(pof_result$incl.cov) && (is.matrix(pof_result$incl.cov) || is.data.frame(pof_result$incl.cov))) {
      m <- as.matrix(pof_result$incl.cov)
      cn <- colnames(m)
      if (!is.null(cn) && ("incl" %in% cn || "inclS" %in% cn || "cov.r" %in% cn || "covS" %in% cn)) return(m)
    }
  }, error = function(e) NULL)
  ic
}

format_solution_table <- function(min_result, solution_type = "parsimonious", data = NULL, outcome = NULL) {
  if (is.null(min_result$solution)) {
    return(data.frame(solution_term = character(0), raw_coverage = numeric(0), unique_coverage = numeric(0), consistency = numeric(0)))
  }
  ic <- get_ic_matrix_or_pof(min_result, data = data, outcome = outcome)
  if (is.null(ic)) {
    return(data.frame(solution_term = character(0), raw_coverage = numeric(0), unique_coverage = numeric(0), consistency = numeric(0)))
  }
  if (nrow(ic) == 0) {
    return(data.frame(solution_term = character(0), raw_coverage = numeric(0), unique_coverage = numeric(0), consistency = numeric(0)))
  }
  cn <- colnames(ic)
  rn <- rownames(ic)
  if (is.null(rn)) rn <- paste0("M", seq_len(nrow(ic)))
  solution_terms <- as.character(rn)
  pick_col <- function(candidates) { for (c in candidates) if (c %in% cn) return(c); NULL }
  col_covr <- pick_col(c("cov.r", "covS", "raw", "raw.coverage", "CR"))
  col_covu <- pick_col(c("cov.u", "unique", "unique.coverage", "CU", "covU"))
  col_incl <- pick_col(c("incl", "inclS", "consistency"))
  get_col <- function(x, col_name) {
    if (is.null(col_name) || !col_name %in% colnames(x)) return(rep(NA_real_, nrow(x)))
    v <- x[, col_name, drop = TRUE]
    if (is.null(v)) return(rep(NA_real_, nrow(x)))
    as.numeric(v)
  }
  get_one <- function(v, col_name) {
    if (is.null(col_name) || is.null(names(v)) || !col_name %in% names(v)) return(NA_real_)
    as.numeric(v[col_name])
  }
  result <- data.frame(
    solution_term = solution_terms,
    raw_coverage = get_col(ic, col_covr),
    unique_coverage = get_col(ic, col_covu),
    consistency = get_col(ic, col_incl),
    stringsAsFactors = FALSE
  )
  if ("S" %in% rn) {
    overall_row <- ic["S", , drop = TRUE]
    result <- rbind(result, data.frame(
      solution_term = "Overall Solution",
      raw_coverage = get_one(overall_row, col_covr),
      unique_coverage = NA_real_,
      consistency = get_one(overall_row, col_incl),
      stringsAsFactors = FALSE
    ))
  }
  rownames(result) <- NULL
  result
}

# Extract solution for display JSON: term strings (from QCA solution) + metrics from IC (or pof fallback)
extract_solution_for_json <- function(min_result, conditions, data = NULL, outcome = NULL) {
  out <- list(terms = list(), overall_consistency = NA_real_, overall_coverage = NA_real_)
  if (is.null(min_result$solution)) return(out)
  ic <- get_ic_matrix_or_pof(min_result, data = data, outcome = outcome)
  if (is.null(ic) || nrow(ic) == 0) return(out)
  rn <- rownames(ic)
  term_strings <- NULL
  if (is.list(min_result$solution) && length(min_result$solution) > 0) {
    first_sol <- min_result$solution[[1]]
    if (is.character(first_sol) && length(first_sol) > 0) {
      if (length(first_sol) == 1L && grepl(" \\+ ", first_sol)) term_strings <- trimws(strsplit(first_sol, " \\+ ")[[1]])
      else term_strings <- first_sol
    }
  }
  n_terms <- nrow(ic)
  if (is.character(rn) && "S" %in% rn) n_terms <- n_terms - 1
  if (n_terms <= 0) return(out)
  cn <- colnames(ic)
  pick_col <- function(candidates) {
    for (c in candidates) if (c %in% cn) return(c)
    NULL
  }
  col_covr <- pick_col(c("cov.r", "covS", "raw", "raw.coverage", "CR"))
  col_covu <- pick_col(c("cov.u", "unique", "unique.coverage", "CU", "covU"))
  col_incl <- pick_col(c("incl", "inclS", "consistency"))
  get_col <- function(x, col_name) {
    if (is.null(col_name) || !col_name %in% colnames(x)) return(rep(NA_real_, nrow(x)))
    v <- x[, col_name, drop = TRUE]
    if (is.null(v)) return(rep(NA_real_, nrow(x)))
    as.numeric(v)
  }
  get_one <- function(v, col_name) {
    if (is.null(col_name) || is.null(names(v)) || !col_name %in% names(v)) return(NA_real_)
    as.numeric(v[col_name])
  }
  for (i in seq_len(n_terms)) {
    term_label <- if (is.character(term_strings) && length(term_strings) >= i) term_strings[i] else if (!is.null(rn) && length(rn) >= i) rn[i] else paste0("M", i)
    out$terms[[i]] <- list(
      term = term_label,
      raw_coverage = get_col(ic, col_covr)[i],
      unique_coverage = get_col(ic, col_covu)[i],
      consistency = get_col(ic, col_incl)[i]
    )
  }
  if (is.character(rn) && "S" %in% rn) {
    overall_row <- ic["S", , drop = TRUE]
    out$overall_consistency <- get_one(overall_row, col_incl)
    out$overall_coverage <- get_one(overall_row, col_covr)
  }
  return(out)
}
