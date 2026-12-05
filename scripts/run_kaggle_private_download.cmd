@echo off
setlocal
set "ROOT=%~dp0.."
set "PYTHON=C:\Users\Davon\miniconda3\python.exe"
set "SCRIPT=%~dp0download_kaggle_bundle_parallel.py"
set "BUNDLE_DIR=%ROOT%\data\kaggle_private_bundle"
set "OUTPUT=%BUNDLE_DIR%\the-freuid-challenge-2026-ijcai-ecai.zip"
set "PRIVATE_DIR=%ROOT%\data\private_test"

:retry
"%PYTHON%" "%SCRIPT%" --competition the-freuid-challenge-2026-ijcai-ecai --output "%OUTPUT%" --workers 4 --chunk-size-mib 8 --extract-private-dir "%PRIVATE_DIR%" --expected-private-count 134997 >> "%BUNDLE_DIR%\kaggle-parallel.out.log" 2>> "%BUNDLE_DIR%\kaggle-parallel.err.log"
if not errorlevel 1 exit /b 0
timeout /t 60 /nobreak >nul
goto retry
