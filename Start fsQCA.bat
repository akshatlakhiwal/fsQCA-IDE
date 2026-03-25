@echo off
REM Capture batch directory before setlocal so path is not corrupted by delayed expansion
set "BATDIR=%~dp0"
cd /d "%BATDIR%"
if errorlevel 1 (
    echo Could not change to app folder. Make sure the .bat file is in the fsQCA folder.
    goto :end
)
setlocal EnableDelayedExpansion
title fsQCA Research Application
echo.
echo  ============================================
echo   fsQCA Launcher  v1.0
echo   Fuzzy-set Qualitative Comparative Analysis - IDE
echo  ============================================
echo   MIT License. Copyright (c) 2026 Akshat Lakhiwal.
echo.

REM Prefer portable runtimes in tools\ if present
set "PYEXE=python"
set "RSCRIPT="
set "R_HOME="
if exist "%BATDIR%tools\python\python.exe" (
    set "PYEXE=%BATDIR%tools\python\python.exe"
    echo Using portable Python: tools\python
) else (
    set "PYEXE=python"
)
if exist "%BATDIR%tools\R\bin\Rscript.exe" (
    set "RSCRIPT=%BATDIR%tools\R\bin\Rscript.exe"
    set "R_HOME=%BATDIR%tools\R"
    echo Using portable R: tools\R
) else (
    where Rscript >nul 2>nul
    if not errorlevel 1 set "RSCRIPT=Rscript"
)

REM If Python not found, try to install portable Python (self-sufficient)
if "!PYEXE!"=="python" (
    where python >nul 2>nul
    if errorlevel 1 (
        echo Python not found. Installing portable Python - first time only...
        echo This may take a few minutes. Please wait...
        powershell -NoProfile -ExecutionPolicy Bypass -Scope Process -File "%BATDIR%tools\Setup runtimes.ps1"
        if not exist "%BATDIR%tools\python\python.exe" (
            echo Retrying Python setup...
            powershell -NoProfile -ExecutionPolicy Bypass -Scope Process -File "%BATDIR%tools\Setup runtimes.ps1"
        )
        if exist "%BATDIR%tools\python\python.exe" (
            set "PYEXE=%BATDIR%tools\python\python.exe"
            echo Using portable Python: tools\python
        )
    )
)
if "!PYEXE!"=="python" (
    where python >nul 2>nul
    if errorlevel 1 (
        echo Python is still not available. Trying Setup runtimes.ps1 once more...
        powershell -NoProfile -ExecutionPolicy Bypass -Scope Process -File "%BATDIR%tools\Setup runtimes.ps1"
        if exist "%BATDIR%tools\python\python.exe" (
            set "PYEXE=%BATDIR%tools\python\python.exe"
        )
    )
)
if "!PYEXE!"=="python" (
    where python >nul 2>nul
    if errorlevel 1 (
        if not exist "%BATDIR%tools\python\python.exe" (
            echo Python could not be installed automatically. Ensure you have internet and try again.
            echo Or run "tools\Setup runtimes.ps1" as Administrator.
            goto :end
        )
    )
)

REM Install Python dependencies if any core import is missing (not only dash — avoids half-installed envs)
"!PYEXE!" -c "import dash,dash_bootstrap_components,pandas,numpy,plotly" 2>nul
if errorlevel 1 (
    echo Installing required Python packages - first time only...
    "!PYEXE!" -m pip install --upgrade pip --quiet 2>nul
    "!PYEXE!" -m pip install -r requirements.txt --no-warn-script-location --retries 5 --timeout 120
    if errorlevel 1 (
        echo Retrying package installation...
        "!PYEXE!" -m pip install -r requirements.txt --no-warn-script-location --retries 5 --timeout 120
    )
    if errorlevel 1 (
        "!PYEXE!" -c "import dash,dash_bootstrap_components" 2>nul
        if errorlevel 1 (
            echo Package installation failed. Check your internet connection and try again.
            goto :end
        )
    )
    echo.
)

REM Check and install R packages (QCA, jsonlite) before starting - needed for truth tables and analysis
REM R_STATUS: not_found | ok | packages_failed. Only one status line is echoed.
set "R_STATUS=not_found"
if defined RSCRIPT (
    set "R_STATUS=packages_failed"
    echo Checking R packages...
    "!RSCRIPT!" engine/check_r_packages.R
    if not errorlevel 1 (
        set "R_STATUS=ok"
    ) else (
        echo One or more R packages are missing. Installing QCA and jsonlite...
        "!RSCRIPT!" engine/install_r_packages.R
        if errorlevel 1 (
            echo Retrying R package installation...
            "!RSCRIPT!" engine/install_r_packages.R
        )
        "!RSCRIPT!" engine/check_r_packages.R
        if not errorlevel 1 (
            set "R_STATUS=ok"
            echo R packages installed successfully.
        ) else (
            echo R packages could not be installed. In R run: install.packages for QCA and jsonlite
        )
    )
    echo.
)
if "!R_STATUS!"=="not_found" (
    echo R not found. Installing R - first time only...
    echo This may take a few minutes. Please wait...
    powershell -NoProfile -ExecutionPolicy Bypass -Scope Process -File "%BATDIR%tools\Setup R.ps1"
    if not exist "%BATDIR%tools\R\bin\Rscript.exe" (
        echo Retrying R setup...
        powershell -NoProfile -ExecutionPolicy Bypass -Scope Process -File "%BATDIR%tools\Setup R.ps1"
    )
    if not exist "%BATDIR%tools\R\bin\Rscript.exe" (
        REM Fallback: copy from existing R install if present
        for /d %%D in ("%ProgramFiles%\R\R-*") do (
            if not exist "%BATDIR%tools\R\bin\Rscript.exe" (
                echo Copying R from %%D...
                mkdir "%BATDIR%tools\R" 2>nul
                xcopy /E /I /Q /Y "%%D\*" "%BATDIR%tools\R\" >nul 2>nul
            )
        )
        if not exist "%BATDIR%tools\R\bin\Rscript.exe" (
            for /d %%D in ("%ProgramFiles(x86)%\R\R-*") do (
                if not exist "%BATDIR%tools\R\bin\Rscript.exe" (
                    echo Copying R from %%D...
                    mkdir "%BATDIR%tools\R" 2>nul
                    xcopy /E /I /Q /Y "%%D\*" "%BATDIR%tools\R\" >nul 2>nul
                )
            )
        )
    )
    if exist "%BATDIR%tools\R\bin\Rscript.exe" (
        set "RSCRIPT=%BATDIR%tools\R\bin\Rscript.exe"
        set "R_HOME=%BATDIR%tools\R"
        set "R_STATUS=packages_failed"
        echo R ready. Checking R packages...
        "!RSCRIPT!" engine/check_r_packages.R
        if not errorlevel 1 (set "R_STATUS=ok") else (
            "!RSCRIPT!" engine/install_r_packages.R
            if errorlevel 1 (
                echo Retrying R package installation...
                "!RSCRIPT!" engine/install_r_packages.R
            )
            "!RSCRIPT!" engine/check_r_packages.R
            if not errorlevel 1 (set "R_STATUS=ok") else (set "R_STATUS=packages_failed")
        )
    )
)
if "!R_STATUS!"=="not_found" (
    echo R could not be installed automatically. Truth tables will not be available.
    echo You can install R from https://cran.r-project.org/ and run the launcher again.
    echo.
) else if "!R_STATUS!"=="packages_failed" (
    echo R packages QCA and jsonlite could not be installed. In R run: install.packages for QCA and jsonlite
    echo.
)
if "!R_STATUS!"=="ok" (
    echo R and packages OK.
    echo.
)

echo Starting fsQCA...
echo Browser will open automatically when the server is ready.
echo Close this window to stop the app.
echo.

"!PYEXE!" app.py

:end
echo.
echo Press any key to close this window.
pause
