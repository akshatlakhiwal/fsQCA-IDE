# Portable runtimes (optional)

This folder can hold **Python** and **R** so fsQCA runs without requiring them on your system PATH.

## Self-sufficient launcher

**Start fsQCA.bat** will automatically install what is missing (first time only):

- **Python** — If Python is not on PATH, it runs **`Setup runtimes.ps1`** to download portable Python and install pip + app dependencies into `tools\python`.
- **R** — If R is not in `tools\R` or on PATH, it runs **`Setup R.ps1`**, which either copies R from an existing install (Program Files or user Programs) or downloads and installs R from CRAN into `tools\R`.
- **R packages** — After R is available, it checks for QCA and jsonlite and installs them if missing.

No manual setup is required unless automatic setup fails (e.g. no internet or blocked execution policy).

## Manual setup (optional)

1. **Python** (required for the app):
   - Right-click **`Setup runtimes.ps1`** → **Run with PowerShell**
   - Or in PowerShell: `.\Setup runtimes.ps1`
   - This downloads embeddable Python, installs pip, and installs the app's Python dependencies into `tools\python`.

2. **R** (required for truth tables and QCA):
   - **Option A:** Run **`Setup R.ps1`** (PowerShell) to copy R from an existing install or download and install R into `tools\R`.
   - **Option B:** If R is already installed (e.g. in `C:\Program Files\R\`), run **`Copy R to tools.bat`** to copy it into `tools\R`.
   - **Option C:** Install R from https://cran.r-project.org/, then run **`Copy R to tools.bat`**.
   - **Option D:** Manually copy an R installation folder (the one that contains `bin\Rscript.exe`) into this folder and name it `R` (so you have `tools\R\bin\Rscript.exe`).

After setup, **Start fsQCA.bat** will use `tools\python\python.exe` and `tools\R\bin\Rscript.exe` when present; no system PATH needed.

## Folder layout after setup

- `tools/python/` — Python executable and libraries (created by Setup runtimes.ps1).
- `tools/R/` — R installation with `bin/Rscript.exe` (created by Copy R to tools.bat or manually).

You can delete `tools\python` or `tools\R` to stop using the portable runtime; the launcher will fall back to Python/R on PATH if available.
