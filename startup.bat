@echo off
echo ====================================================
echo   SHAP PROJECT - FASTAPI + SERVLET AUTO SETUP
echo ====================================================
echo.

:: Check if Docker is installed
docker --version >nul 2>&1
IF ERRORLEVEL 1 (
    echo [ERROR] Docker is not installed or not added to PATH.
    echo Please install Docker Desktop and restart your system.
    pause
    exit /b
)

echo [INFO] Building Docker images...
docker compose build

echo.
echo [INFO] Starting containers...
docker compose up -d

echo.
echo ====================================================
echo   ✅ FASTAPI running at: http://localhost:8000
echo   ✅ SERVLET running at: http://localhost:8080/ShapServletProject
echo ====================================================

pause
