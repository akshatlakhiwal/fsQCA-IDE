# fsQCA IDE — Mac

This folder is a **Mac-only** copy of fsQCA IDE. Copy or move it anywhere on your Mac and run it there.

## Quick start

1. **Copy this entire folder** to your Mac (e.g. Desktop or Documents).
2. **Double-click `Start_fsQCA.command`**
3. If you see **"you do not have sufficient privileges"** or **"cannot be opened"** — use the fix below.
4. The launcher will check Python and R, install packages if needed, and start the app. Your browser will open at http://localhost:8050

**Keep the Terminal window open** while using fsQCA.

## Requirements

- **macOS**
- **Python 3.8+** — [python.org](https://www.python.org/) or `brew install python3`
- **R** — [CRAN](https://cran.r-project.org/) or `brew install r`
- **R packages:** QCA, jsonlite (launcher will try to install them)

## What this folder contains

- Same application as the full fsQCA project, without Windows-only files.
- No `tools/R` or `tools/python` (Mac uses system Python and R).
- No `.bat` or PowerShell scripts.
- Empty `data/`, `runs/`, `specs/` — the app will create content when you use it.

## "Insufficient privileges" or "cannot be opened"

macOS often blocks scripts that were copied from another computer or downloaded. Do this **once**:

1. Open **Terminal** (Applications → Utilities → Terminal).
2. Go to this folder (replace with your actual path, e.g. `~/Desktop/fsQCA-Mac`):
   ```bash
   cd "/path/to/fsQCA-Mac"
   ```
3. Run these two commands:
   ```bash
   chmod +x Start_fsQCA.command
   xattr -cr Start_fsQCA.command
   ```
   (`chmod +x` makes it executable; `xattr -cr` removes the "quarantine" flag that blocks copied files.)
4. Double-click **Start_fsQCA.command** again. If macOS still asks to confirm, choose **Open**.

**Alternative (no Terminal):** Right-click **Start_fsQCA.command** → **Open** → **Open**. You may need to do this once; afterward double-click can work.

## Troubleshooting

- **Python not found** — Install Python 3.8+ and ensure `python3` is on your PATH.
- **R not found** — Install R from CRAN or Homebrew.
- **Double-click does nothing** — Use the "Insufficient privileges" fix above.

---

MIT License. Copyright (c) 2026 Akshat Lakhiwal.  
Terry College of Business, University of Georgia.
