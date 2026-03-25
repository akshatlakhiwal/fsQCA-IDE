#!/bin/bash
# fsQCA IDE launcher for macOS — double-click to run.
# This script must live in the MAC/ folder; the app runs from the parent fsQCA folder.

# So double-click works next time (no-op if already executable)
chmod +x "$0" 2>/dev/null || true

set -e
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

cd "$PROJECT_ROOT" || {
    echo "Could not change to app folder. Make sure Start_fsQCA.command is inside the MAC folder."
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

# --- Python ---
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
    echo "Python 3.8+ not found. Install Python from https://www.python.org/ or run: brew install python3"
    echo "Then run this launcher again."
    read -r -p "Press Enter to close."
    exit 1
fi

echo "Using Python: $PYEXE"

# --- Install Python dependencies if dash is missing ---
if ! "$PYEXE" -c "import dash" 2>/dev/null; then
    echo "Installing required Python packages (first time only)..."
    if ! "$PYEXE" -m pip install -r requirements.txt; then
        echo ""
        echo "Installation failed. In Terminal run:"
        echo "  cd \"$PROJECT_ROOT\""
        echo "  $PYEXE -m pip install -r requirements.txt"
        echo ""
        read -r -p "Press Enter to close."
        exit 1
    fi
    echo ""
fi

# --- R and R packages ---
RSCRIPT=""
if command -v Rscript &>/dev/null; then
    RSCRIPT="Rscript"
fi

R_STATUS="not_found"
if [ -n "$RSCRIPT" ]; then
    R_STATUS="packages_failed"
    echo "Checking R packages..."
    if "$RSCRIPT" engine/check_r_packages.R 2>/dev/null; then
        R_STATUS="ok"
    else
        echo "One or more R packages are missing. Installing QCA and jsonlite..."
        if "$RSCRIPT" engine/install_r_packages.R 2>/dev/null; then
            R_STATUS="ok"
            echo "R packages installed successfully."
        else
            echo "R packages could not be installed automatically."
            echo "In R run: install.packages(c(\"QCA\", \"jsonlite\"))"
        fi
    fi
    echo ""
fi

if [ "$R_STATUS" = "not_found" ]; then
    echo "R not found. Truth tables and QCA minimization will not be available."
    echo "Install R from https://cran.r-project.org/ or run: brew install r"
    echo "Then run this launcher again."
    echo ""
elif [ "$R_STATUS" = "packages_failed" ]; then
    echo "R packages QCA and jsonlite could not be installed. In R run:"
    echo "  install.packages(c(\"QCA\", \"jsonlite\"))"
    echo ""
fi

if [ "$R_STATUS" = "ok" ]; then
    echo "R and packages OK."
    echo ""
fi

echo "Starting fsQCA..."
echo "Browser will open automatically when the server is ready."
echo "Close this window to stop the app."
echo ""

"$PYEXE" app.py

echo ""
read -r -p "Press Enter to close."
