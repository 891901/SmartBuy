@echo off
title SmartBuy - Model Training & Pipeline ETL
echo ======================================================================
echo           SmartBuy: Re-training ML Models and Refreshing DB
echo ======================================================================
echo.

set PYTHON_CMD="C:\Users\ronyk\AppData\Local\Programs\Python\Python312\python.exe"
if not exist %PYTHON_CMD% (
    set PYTHON_CMD=python
)

set PYTHONIOENCODING=utf-8
%PYTHON_CMD% pipeline_analysis.py
echo.
echo [DONE] Training and database sync finished successfully.
pause
