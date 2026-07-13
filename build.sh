#!/usr/bin/env bash
set -e

echo "======================================================================"
echo " Starting MLIR Dialect for Tensor Operation Build & Verification"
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
echo "Step 1: Compiling Python sources..."
$PYTHON_CMD -m py_compile \
    dialect.py \
    ir_builder.py \
    passes.py \
    verifier.py \
    main.py \
    codegen.py \
    llvm_backend.py \
    parse.py \
    tests.py \
    test_demo.py \
    tests/test_llvm_codegen.py \
    tests/test_c_frontend.py \
    tests/driver.py

echo ""
echo "Step 2: Running smoke tests (tests.py)..."
$PYTHON_CMD -m unittest tests.py

echo ""
echo "Step 3: Running targeted feature tests (test_demo.py)..."
$PYTHON_CMD test_demo.py

echo ""
echo "Step 4: Running end-to-end LLVM codegen tests (tests/test_llvm_codegen.py)..."
$PYTHON_CMD tests/test_llvm_codegen.py

echo ""
echo "Step 5: Running C frontend tests (tests/test_c_frontend.py)..."
$PYTHON_CMD tests/test_c_frontend.py

echo ""
echo "======================================================================"
echo " [SUCCESS] All build compilation and unit tests passed successfully!"
echo "======================================================================"