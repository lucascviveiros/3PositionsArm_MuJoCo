@echo off
setlocal

cd /d "%~dp0"
set "MUJOCO_GL=glfw"

echo Starting the MuJoCo pick-and-place demonstration...
python run_lab.py --experiment pick_and_place --loop --output-dir outputs\bat_pick_place

if errorlevel 1 (
    echo.
    echo The demonstration ended with an error.
    pause
    exit /b 1
)

echo.
echo Demonstration finished. Results are in outputs\bat_pick_place.
pause
