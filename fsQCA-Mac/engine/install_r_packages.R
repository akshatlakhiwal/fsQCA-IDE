#!/usr/bin/env Rscript
# install_r_packages.R - Install R dependencies for fsQCA (run once per system).
# Usage: Rscript engine/install_r_packages.R
# Or from R: source("engine/install_r_packages.R")

required <- c("QCA", "jsonlite")
missing <- required[!sapply(required, function(p) requireNamespace(p, quietly = TRUE))]

if (length(missing) == 0) {
  message("All required R packages are already installed: ", paste(required, collapse = ", "))
  quit(save = "no", status = 0)
}

message("Installing R packages: ", paste(missing, collapse = ", "))
install.packages(missing, repos = "https://cloud.r-project.org/")
if (all(sapply(missing, function(p) requireNamespace(p, quietly = TRUE)))) {
  message("Done. Required R packages: ", paste(required, collapse = ", "))
} else {
  message("Installation may have failed for some packages. In R run: install.packages(c(\"QCA\", \"jsonlite\"))")
  quit(save = "no", status = 1)
}
