@echo off
REM Copy an existing R installation into tools\R so fsQCA can use it without R on PATH.
cd /d "%~dp0"
set "TOOLS=%~dp0"
set "TARGET=%TOOLS%R"
if exist "%TARGET%\bin\Rscript.exe" (
    echo tools\R already exists with Rscript. Skipping.
    goto :end
)

set "PF=%ProgramFiles%\R"
if not exist "%PF%" (
    echo R not found in %PF%
    echo Install R from https://cran.r-project.org/ then run this again.
    goto :end
)

REM Use latest R-* folder
set "R_SRC="
for /d %%D in ("%PF%\R-*") do set "R_SRC=%%D"
if not defined R_SRC (
    echo No R-* folder found in %PF%
    goto :end
)

echo Copying R from %R_SRC% to tools\R ...
echo This may take a minute.
xcopy /E /I /Q /Y "%R_SRC%" "%TARGET%" >nul
if errorlevel 1 (
    echo Copy failed.
    goto :end
)
echo Done. tools\R is ready. Run "Start fsQCA.bat" to use it.
:end
echo.
pause
