@echo off
rem Builds the Hermes application (a folder with Hermes.exe) in the hermes_build conda environment.
rem
rem Usage:    build\build_exe.bat [conda_environment_path] [target_folder]
rem Defaults: %USERPROFILE%\miniconda3\envs\hermes_build  ->  %USERPROFILE%\Hermes
rem
rem When Hermes from the target folder is running (its files are locked), the new build goes to
rem the "NEW VERSION" subfolder of the app folder instead; close Hermes and copy it over the app
rem folder. The next build into a closed app replaces the whole folder, "NEW VERSION" included.
rem
rem The hermes_build environment has the library versions from environment.yml (the same file
rem the development environment is created from, so tests run with the libraries of Hermes.exe;
rem OpenBLAS instead of Intel MKL). Creating it:
rem   conda env create -f environment.yml -n hermes_build
rem numba is required: without it the conic model's objective function runs many times slower
rem and --self-test fails.

setlocal
set "ENV=%USERPROFILE%\miniconda3\envs\hermes_build"
if not "%~1"=="" set "ENV=%~1"
set "DIST=%USERPROFILE%"
if not "%~2"=="" set "DIST=%~2"

rem PATH as after "conda activate": PyInstaller looks here for native DLLs (pagmo, tbb, boost, cspice).
set "PATH=%ENV%;%ENV%\Library\mingw-w64\bin;%ENV%\Library\usr\bin;%ENV%\Library\bin;%ENV%\Scripts;%ENV%\bin;%PATH%"

set "APP=%DIST%\Hermes"
set "NEW=%APP%\NEW VERSION"
set "OUT=%DIST%"
powershell -NoProfile -Command "if (Get-Process Hermes -ErrorAction SilentlyContinue | Where-Object { $_.Path -like '%APP%\*' }) { exit 1 }"
if errorlevel 1 (
    set "OUT=%TEMP%\hermes-dist"
    echo Hermes is running - the new version will go to "%NEW%".
)

rem pushd also handles \\wsl$\... paths (maps them to a temporary drive letter).
pushd "%~dp0.."
"%ENV%\python.exe" -m PyInstaller --noconfirm --distpath "%OUT%" --workpath "%TEMP%\hermes-build" build\hermes.spec
set ERR=%ERRORLEVEL%
popd

if not "%ERR%"=="0" (
    echo.
    echo Build failed ^(code %ERR%^).
    exit /b %ERR%
)
if /i "%OUT%"=="%DIST%" goto done

rem The running app: move the build into NEW VERSION (robocopy also moves across drives).
if exist "%NEW%" rmdir /s /q "%NEW%"
if exist "%NEW%" (
    echo.
    echo Cannot remove "%NEW%" ^(is the version from this folder running?^).
    exit /b 1
)
robocopy "%OUT%\Hermes" "%NEW%" /E /MOVE /NFL /NDL /NJH /NJS /NP >nul
if errorlevel 8 (
    echo.
    echo Could not move the files to "%NEW%".
    exit /b 1
)
echo.
echo Done: %NEW%\Hermes.exe
echo Close Hermes and copy the contents of "%NEW%" to "%APP%" ^(replacing files^).
exit /b 0

:done
echo.
echo Done: %APP%\Hermes.exe
echo Test without a window: "%APP%\Hermes.exe" --self-test "%TEMP%\hermes_self_test.txt"
