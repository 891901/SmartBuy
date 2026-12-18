@echo off
title SmartBuy - AI Market & Price Intelligence System
cls
echo ======================================================================
echo           Starting SmartBuy Platform (http://127.0.0.1:5000)
echo ======================================================================
echo.

set PYTHON_BIN=""
where python >nul 2>nul
if %errorlevel% equ 0 (
    set PYTHON_BIN=python
) else (
    if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" (
        set PYTHON_BIN="%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
    ) else (
        where py >nul 2>nul
        if %errorlevel% equ 0 (
            set PYTHON_BIN=py
        )
    )
)

if %PYTHON_BIN%=="" (
    echo [ERROR] Python not found in PATH or standard installation directory!
    echo Please install Python 3.10+ or add it to PATH.
    pause
    exit /b 1
)

echo [INFO] Using Python interpreter: %PYTHON_BIN%
echo [INFO] Booting SmartBuy Flask Server...
echo [INFO] Your browser will open automatically at http://127.0.0.1:5000
echo.

%PYTHON_BIN% app.py
pause
