@echo off
rem Builds the Hermes application like build_exe.bat, but from scratch: first removes PyInstaller's
rem working folder (%TEMP%\hermes-build), so no cached module archive is reused.
rem
rem Use it when the built app runs older code than the sources: PyInstaller reuses its cached module
rem archive when it is newer than the source files, so a build started just before a source change keeps
rem the old code in later builds (seen on 2026-10-02: new translations, old Python modules).
rem
rem Usage: build\build_exe_clean.bat [conda_environment_path] [target_folder]  (as build_exe.bat)

setlocal
if exist "%TEMP%\hermes-build" rmdir /s /q "%TEMP%\hermes-build"
if exist "%TEMP%\hermes-build" (
    echo Cannot remove "%TEMP%\hermes-build".
    exit /b 1
)
call "%~dp0build_exe.bat" %*
exit /b %ERRORLEVEL%
