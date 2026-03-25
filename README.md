# fsQCA IDE

Local desktop application for fuzzy-set Qualitative Comparative Analysis (fsQCA) using R's QCA package. Save or clone this folder anywhere on your computer; all paths (data, runs, specs) are stored relative to the folder so the tool is fully portable.

## Two download options

- **Windows (full folder):** Use this entire folder. Double-click **Start fsQCA.bat**. Optional: use `tools/` for portable Python and R (see `tools/README.md`).
- **Mac (Mac-only folder):** Copy the **`fsQCA-Mac`** folder to your Mac. It contains only what Mac needs (no Windows tools or scripts). Double-click **Start_fsQCA.command** inside `fsQCA-Mac`.  
  To regenerate `fsQCA-Mac` after code changes, run: `python build_fsQCA_Mac.py`.

## Requirements

- **Python 3.8+:** `pip install -r requirements.txt`
- **R 3.6+** and R packages **QCA**, **jsonlite** (needed for truth tables and QCA runs):
  - One-time install: from the fsQCA folder run  
    `Rscript engine/install_r_packages.R`
  - Or in R: `install.packages(c("QCA", "jsonlite"))`

**Optional — portable runtimes (no system install):** You can put Python and R inside the project so nothing is required on PATH. See **`tools/README.md`**. Run **`tools\Setup runtimes.ps1`** (PowerShell) to download portable Python, then **`tools\Setup R.ps1`** or **`tools\Copy R to tools.bat`** to set up R in `tools\R`. After that, **Start fsQCA.bat** (Windows) uses `tools\python` and `tools\R` automatically.

## Run the app

From the folder where you saved or cloned fsQCA:

```bash
cd path/to/fsQCA
python app.py
```

- **Windows:** Double-click **Start fsQCA.bat**. Then open **http://localhost:8050**.
- **macOS:** Use the **MAC** folder: double-click **MAC/Start_fsQCA.command** (see **MAC/README.md** for details). The launcher checks Python, R, and packages like the Windows launcher.

## Structure

- `app.py` – Dash app (cross-sectional and **categorical** multi-slice workflows; legacy URLs `/longitudinal` redirect to `/categorical`)
- `engine/` – R scripts (run_qca.R, calibration.R, minimization.R, helpers.R)
- `utils/` – spec_builder.py, batch_runner.py
- `data/` – uploaded CSVs (created on first use)
- `runs/` – analysis outputs (created on first run)
- `specs/` – saved specifications

All of these paths are relative to the fsQCA folder so you can move the folder and runs still work.

## Command-line R engine

From the fsQCA folder:

```bash
Rscript engine/run_qca.R runs/run_YYYY_MM_DD_HHMM/spec.json
```

## License

MIT License. See the **LICENSE** file in this folder.
