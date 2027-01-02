# Start TraceMark Backend (FastAPI + Trained WavLM) and React Frontend together
$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot

Write-Host "Starting TraceMark FastAPI Backend on http://127.0.0.1:8000 ..." -ForegroundColor Cyan
Start-Process powershell -ArgumentList @(
    "-NoExit",
    "-Command",
    "cd '$RepoRoot'; `$env:PYTHONPATH='src'; `$env:TRACEMARK_WATERMARK_ENGINE='dsp'; `$env:TRACEMARK_DEEPFAKE_DETECTOR='hf'; `$env:TRACEMARK_DEEPFAKE_MODEL_ID='./checkpoints/tracemark-deepfake-v1'; uvicorn tracemark.api:app --host 127.0.0.1 --port 8000"
)

Write-Host "Starting TraceMark React SaaS Frontend on http://localhost:5173 ..." -ForegroundColor Green
Start-Process powershell -ArgumentList @(
    "-NoExit",
    "-Command",
    "cd '$RepoRoot\frontend'; npm run dev"
)

Write-Host "TraceMark is launching! Open http://localhost:5173 in your browser." -ForegroundColor Yellow
