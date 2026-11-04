@echo off
echo ============================================================
echo   Installing CUDA-enabled PyTorch for RTX 3050
echo   This downloads ~2GB - keep this window open.
echo ============================================================

pip install torch==2.6.0+cu124 torchvision==0.21.0+cu124 ^
    --index-url https://download.pytorch.org/whl/cu124 ^
    --force-reinstall --no-deps ^
    --timeout 300 ^
    --retries 10

if %ERRORLEVEL% EQU 0 (
    echo.
    echo SUCCESS! Verifying CUDA support...
    python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No GPU')"
) else (
    echo.
    echo FAILED. Trying alternative: cu121 build...
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121 --force-reinstall --no-deps --timeout 300 --retries 10
    python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
)
pause

