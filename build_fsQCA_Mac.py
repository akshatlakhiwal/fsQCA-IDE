#!/usr/bin/env python3
"""
Build fsQCA-Mac/ — a Mac-only copy of fsQCA with no Windows files.
Run from the fsQCA project root: python build_fsQCA_Mac.py
Output: fsQCA-Mac/ folder ready to zip or copy to a Mac.
"""

import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
MAC_FOLDER = PROJECT_ROOT / "fsQCA-Mac"

# Files/dirs to copy (relative to project root). No tools/R, tools/python, no .bat/.ps1
FILES_TO_COPY = [
    "app.py",
    "topography.py",
    "requirements.txt",
    "LICENSE",
]
DIRS_TO_COPY = [
    "engine",
    "fsqca_analysis",
    "utils",
]

# When copying dirs, ignore these
IGNORE_PATTERNS = shutil.ignore_patterns(
    "__pycache__", "*.pyc", ".DS_Store", "*.pyo"
)


def main():
    if MAC_FOLDER.exists():
        shutil.rmtree(MAC_FOLDER)
    MAC_FOLDER.mkdir(parents=True)

    for f in FILES_TO_COPY:
        src = PROJECT_ROOT / f
        if src.exists():
            shutil.copy2(src, MAC_FOLDER / f)

    for d in DIRS_TO_COPY:
        src = PROJECT_ROOT / d
        if src.is_dir():
            shutil.copytree(src, MAC_FOLDER / d, ignore=IGNORE_PATTERNS)

    # Empty dirs for data, runs, specs
    for sub in ["data", "runs", "specs"]:
        (MAC_FOLDER / sub).mkdir(exist_ok=True)
        (MAC_FOLDER / sub / ".gitkeep").write_text("")

    # Launcher at root (PROJECT_ROOT = script dir)
    launcher = """#!/bin/bash
# fsQCA IDE launcher for macOS — double-click to run.
# This folder is the project root (Mac-only copy).

chmod +x "$0" 2>/dev/null || true

set -e
PROJECT_ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_ROOT" || {
    echo "Could not change to app folder."
    read -r -p "Press Enter to close."
    exit 1
}

echo ""
echo "  ============================================"
echo "   fsQCA Launcher  v1.0  (macOS)"
echo "   Fuzzy-set Qualitative Comparative Analysis - IDE"
echo "  ============================================"
echo "   MIT License. Copyright (c) 2026 Akshat Lakhiwal."
echo ""

PYEXE=""
for cmd in python3 python; do
    if command -v "$cmd" &>/dev/null; then
        if "$cmd" -c "import sys; sys.exit(0 if sys.version_info >= (3, 8) else 1)" 2>/dev/null; then
            PYEXE="$cmd"
            break
        fi
    fi
done

if [ -z "$PYEXE" ]; then
    echo "Python 3.8+ not found. Install from https://www.python.org/ or: brew install python3"
    read -r -p "Press Enter to close."
    exit 1
fi

echo "Using Python: $PYEXE"

if ! "$PYEXE" -c "import dash" 2>/dev/null; then
    echo "Installing required Python packages (first time only)..."
    if ! "$PYEXE" -m pip install -r requirements.txt; then
        echo "Failed. In Terminal run: cd \\"$PROJECT_ROOT\\" && $PYEXE -m pip install -r requirements.txt"
        read -r -p "Press Enter to close."
        exit 1
    fi
    echo ""
fi

R_STATUS="not_found"
if command -v Rscript &>/dev/null; then
    R_STATUS="packages_failed"
    echo "Checking R packages..."
    if Rscript engine/check_r_packages.R 2>/dev/null; then
        R_STATUS="ok"
    else
        echo "Installing R packages QCA and jsonlite..."
        if Rscript engine/install_r_packages.R 2>/dev/null; then
            R_STATUS="ok"
            echo "R packages installed."
        else
            echo "Install in R: install.packages(c(\\"QCA\\", \\"jsonlite\\"))"
        fi
    fi
    echo ""
fi

if [ "$R_STATUS" = "not_found" ]; then
    echo "R not found. Install from https://cran.r-project.org/ or: brew install r"
    echo ""
elif [ "$R_STATUS" = "packages_failed" ]; then
    echo "R packages: install.packages(c(\\"QCA\\", \\"jsonlite\\")) in R"
    echo ""
fi

if [ "$R_STATUS" = "ok" ]; then
    echo "R and packages OK."
    echo ""
fi

echo "Starting fsQCA... Browser will open at http://localhost:8050"
echo "Close this window to stop the app."
echo ""

( sleep 15 && open "http://localhost:8050/" ) 2>/dev/null &

"$PYEXE" app.py

echo ""
read -r -p "Press Enter to close."
"""
    (MAC_FOLDER / "Start_fsQCA.command").write_text(launcher, newline="\n")

    # README for Mac-only folder
    readme = """# fsQCA IDE — Mac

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
"""
    (MAC_FOLDER / "README.md").write_text(readme, encoding="utf-8")

    print("Built:", MAC_FOLDER)
    print("Contents: app, engine, fsqca_analysis, utils, data, runs, specs, Start_fsQCA.command, README.md, requirements.txt, LICENSE")
    print("Copy the entire fsQCA-Mac folder to your Mac and double-click Start_fsQCA.command.")


if __name__ == "__main__":
    main()
