@echo off
REM Visualization Script for Adversarial Pursuit
REM Usage: visualize.bat [checkpoint_name] [num_episodes]

setlocal

if "%1"=="" (
    echo Usage: visualize.bat [checkpoint_name] [num_episodes]
    echo.
    echo Examples:
    echo   visualize.bat nges_standard_seed42_best 3
    echo   visualize.bat nges_standard_seed42_final 5
    echo.
    echo Available checkpoints:
    dir /b results\checkpoints\*.pt
    exit /b 1
)

set CHECKPOINT=results\checkpoints\%1.pt
set EPISODES=%2
if "%EPISODES%"=="" set EPISODES=3

echo.
echo ============================================================
echo   Visualizing: %1
echo   Episodes: %EPISODES%
echo ============================================================
echo.

venv_magent2\Scripts\python.exe visualize_simple.py ^
    --checkpoint %CHECKPOINT% ^
    --episodes %EPISODES% ^
    --output visualizations ^
    --seed 99999 ^
    --device cpu

echo.
echo ============================================================
echo   Done! Check the visualizations folder.
echo ============================================================
pause
