#!/usr/bin/env bash
set -e

echo "======================================================================"
echo " Running MLIR Dialect for Tensor Operation Pipeline"
echo "======================================================================"

# Auto-detect and activate virtual environment if it exists
if [ -d "venv" ]; then
    if [ -f "venv/bin/activate" ]; then
        echo "Activating virtual environment from venv/bin/activate..."
        source venv/bin/activate
    elif [ -f "venv/Scripts/activate" ]; then
        echo "Activating virtual environment from venv/Scripts/activate..."
        source venv/Scripts/activate
    fi
fi

# Detect Python command
if command -v python3 >/dev/null 2>&1; then
    PYTHON_CMD="python3"
else
    PYTHON_CMD="python"
fi

echo "Using python command: $PYTHON_CMD"
echo "======================================================================"
echo ""

$PYTHON_CMD main.py "$@"