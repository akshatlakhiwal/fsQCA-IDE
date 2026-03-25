#!/usr/bin/env Rscript
# check_r_packages.R - Verify that QCA and jsonlite are installed (for fsQCA IDE).
# Usage: Rscript engine/check_r_packages.R
# Exit 0 if OK; exit 1 and print message to stderr if any package is missing.

required <- c("QCA", "jsonlite")
missing <- required[!sapply(required, function(p) requireNamespace(p, quietly = TRUE))]

if (length(missing) > 0) {
  cat("MISSING:", paste(missing, collapse = ","), "\n", file = stderr())
  quit(save = "no", status = 1)
}
quit(save = "no", status = 0)
