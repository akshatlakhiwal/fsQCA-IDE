# calibration.R - Direct calibration for fuzzy sets

calibrate_variable <- function(data, var_name, thresholds, log_file) {
  log_message(paste("Calibrating variable:", var_name), log_file)
  if (!var_name %in% names(data)) stop(paste("Variable not found in data:", var_name))
  x <- data[[var_name]]
  if (!all(c("full_in", "crossover", "full_out") %in% names(thresholds))) {
    stop(paste("Thresholds for", var_name, "must include: full_in, crossover, full_out"))
  }
  full_in <- thresholds$full_in
  crossover <- thresholds$crossover
  full_out <- thresholds$full_out
  if (full_out < crossover && crossover < full_in) {
    calibrated <- QCA::calibrate(x, type = "fuzzy", method = "direct", thresholds = c(full_out, crossover, full_in), logistic = TRUE)
  } else if (full_in < crossover && crossover < full_out) {
    calibrated <- QCA::calibrate(x, type = "fuzzy", method = "direct", thresholds = c(full_in, crossover, full_out), logistic = TRUE)
  } else {
    stop(paste("Invalid threshold order for", var_name, "- must be monotonic"))
  }
  log_message(paste("Calibration complete for", var_name), log_file)
  return(calibrated)
}

apply_calibration <- function(data, spec, log_file) {
  if (!"calibration" %in% names(spec) || !is.list(spec$calibration) || !isTRUE(spec$calibration$enabled)) {
    log_message("Calibration disabled, using data as-is", log_file)
    return(data)
  }
  log_message("Starting calibration process", log_file)
  calib_spec <- spec$calibration
  if (calib_spec$method != "direct") stop("Only direct calibration method is currently supported")
  if (!"thresholds" %in% names(calib_spec)) stop("Calibration thresholds not specified")
  calibrated_data <- data
  for (var_name in names(calib_spec$thresholds)) {
    if (var_name %in% names(data)) {
      calibrated_data[[var_name]] <- calibrate_variable(calibrated_data, var_name, calib_spec$thresholds[[var_name]], log_file)
    } else {
      warning(paste("Variable", var_name, "specified in calibration but not found in data"))
    }
  }
  log_message("Calibration complete", log_file)
  return(calibrated_data)
}

apply_negation <- function(data, negated_vars, log_file) {
  if (is.null(negated_vars) || length(negated_vars) == 0) return(data)
  log_message(paste("Applying negation to:", paste(negated_vars, collapse = ", ")), log_file)
  for (var in negated_vars) {
    if (var %in% names(data)) {
      data[[var]] <- 1 - data[[var]]
      log_message(paste("Negated variable:", var), log_file)
    } else {
      warning(paste("Variable", var, "specified for negation but not found in data"))
    }
  }
  return(data)
}
