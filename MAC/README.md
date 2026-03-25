# fsQCA IDE — macOS

This folder contains the **Mac launcher** for fsQCA IDE. The application itself (Python app, R engine, data) lives in the **parent folder** (the main fsQCA project). Double-click the launcher to start the app with the same behavior as the Windows version.

## Quick start

1. **Double-click `Start_fsQCA.command`**
2. If you see **"you do not have sufficient privileges"** or **"cannot be opened"** — see **"Insufficient privileges"** below.
3. The launcher will check for Python, R, and required packages; install Python dependencies if needed; then start the app and open your browser at http://localhost:8050.


**Keep the Terminal window open** while using fsQCA. Closing it stops the app.

---

## Requirements

- **macOS** (tested on recent macOS versions)
- **Python 3.8+** — [python.org](https://www.python.org/) or `brew install python3`
- **R** (for truth tables and QCA) — [CRAN](https://cran.r-project.org/) or `brew install r`
- **R packages:** QCA, jsonlite (installed automatically by the launcher when possible, or see below)

---

## What the launcher does (same as Windows)

1. **Python** — Uses `python3` or `python` on your PATH. If the `dash` package is missing, it runs `pip install -r requirements.txt` (first time only).
2. **R** — Uses `Rscript` from your PATH (no portable R in a `tools` folder on Mac).
3. **R packages** — Runs `engine/check_r_packages.R`; if QCA or jsonlite is missing, runs `engine/install_r_packages.R`. If that fails, it shows instructions to install from R.
4. **Browser** — Opens http://localhost:8050 automatically when the server is ready.
5. **App** — Runs `python3 app.py` (or `python app.py`) from the fsQCA project root.

All processing is local; no data are sent to external servers.

---

## Manual setup (if launcher fails)

1. **Install Python 3.8+**  
   - From [python.org](https://www.python.org/downloads/) or:  
     `brew install python3`

2. **Install Python dependencies**  
   In Terminal:
   ```bash
   cd "/path/to/fsQCA"
   python3 -m pip install -r requirements.txt
   ```

3. **Install R**  
   - From [CRAN for macOS](https://cran.r-project.org/bin/macosx/) or:  
     `brew install r`

4. **Install R packages**  
   In Terminal:
   ```bash
   cd "/path/to/fsQCA"
   Rscript engine/install_r_packages.R
   ```
   Or in R: `install.packages(c("QCA", "jsonlite"))`

5. **Start the app**  
   Double-click `Start_fsQCA.command` or in Terminal:
   ```bash
   cd "/path/to/fsQCA/MAC"
   ./Start_fsQCA.command
   ```
   Or from the project root: `python3 app.py`

---

## Folder layout

- **MAC/** — Mac launcher and this README.
  - `Start_fsQCA.command` — Double-click to run (same role as `Start fsQCA.bat` on Windows).
  - `README.md` — This file.
  - `tools/` — Optional Mac setup notes (see `tools/README.md`).
- **Parent folder (fsQCA)** — Main application: `app.py`, `engine/`, `requirements.txt`, `data/`, `runs/`, etc. The launcher runs the app from here.

---

## "Insufficient privileges" or "cannot be opened"

macOS often blocks scripts copied from another computer. In **Terminal**, run (use your actual path to the fsQCA folder):

```bash
cd "/path/to/fsQCA/MAC"
chmod +x Start_fsQCA.command
xattr -cr Start_fsQCA.command
```

Then double-click **Start_fsQCA.command** again. If macOS still asks to confirm, choose **Open**.

**Alternative:** Right-click **Start_fsQCA.command** → **Open** → **Open** (once).

---

## Troubleshooting

- **“Python 3.8+ not found”** — Install Python and ensure `python3` (or `python`) is on your PATH. Restart Terminal after installing.
- **“R not found”** — Install R from CRAN or Homebrew; ensure `Rscript` is on your PATH.
- **“R packages could not be installed”** — Open R and run: `install.packages(c("QCA", "jsonlite"))`, then run the launcher again.
- **Port 8050 already in use** — Another process is using it. Stop that process or change the port in `app.py` (e.g. `port=8051`).
- **Double-click does nothing** — Use the "Insufficient privileges" steps above.

---

MIT License. Copyright (c) 2026 Akshat Lakhiwal.  
Terry College of Business, University of Georgia.
