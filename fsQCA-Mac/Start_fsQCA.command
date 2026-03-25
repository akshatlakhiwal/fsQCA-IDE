#!/bin/bash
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
        echo "Failed. In Terminal run: cd \"$PROJECT_ROOT\" && $PYEXE -m pip install -r requirements.txt"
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
            echo "Install in R: install.packages(c(\"QCA\", \"jsonlite\"))"
        fi
    fi
    echo ""
fi

if [ "$R_STATUS" = "not_found" ]; then
    echo "R not found. Install from https://cran.r-project.org/ or: brew install r"
    echo ""
elif [ "$R_STATUS" = "packages_failed" ]; then
    echo "R packages: install.packages(c(\"QCA\", \"jsonlite\")) in R"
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
