#!/usr/bin/env bash
set -e

echo "Compiling Python sources..."
python -m py_compile dialect.py ir_builder.py passes.py verifier.py main.py tests.py

echo "Running unit tests..."
python -m unittest tests.py

echo "Build and tests completed successfully."