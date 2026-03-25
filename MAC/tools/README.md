# Mac tools (optional)

On **Windows**, the main fsQCA folder has a `tools/` directory with scripts to install portable Python and R so the app can run without them on the system PATH.

On **macOS**, the launcher in **MAC/** does **not** use a portable Python or R in this folder. It uses:

- **Python** — `python3` or `python` from your PATH (from python.org, Homebrew, or your system).
- **R** — `Rscript` from your PATH (from CRAN or Homebrew).

So you do **not** need to put Python or R inside `MAC/tools/`. The launcher (`Start_fsQCA.command`) performs the same **installation checks** as the Windows launcher:

1. Checks for Python 3.8+.
2. Installs Python dependencies (`pip install -r requirements.txt`) if `dash` is missing.
3. Checks for `Rscript`.
4. Checks for R packages QCA and jsonlite; runs `engine/install_r_packages.R` if needed.
5. Starts the app and opens the browser.

If you prefer to install R via Homebrew:

```bash
brew install r
```

Then run the launcher; it will find `Rscript` and install the R packages if necessary.
