# MLIR Dialect for Tensor Operations

This repository implements a custom tensor computation dialect named `tensor_ops` using the `xdsl` Python IR framework. It demonstrates:

- custom dialect and operation definitions,
- IR construction for tensor programs,
- verification and shape safety checks,
- optimization passes,
- lowering from the custom dialect into standard MLIR dialects.

## Project Overview

The `tensor_ops` dialect exposes higher-level tensor operations on tensors of floating-point values, including:

- Binary elementwise ops: `add`, `sub`, `mul`, `div`
- Unary activation ops: `relu`, `sigmoid`
- 2D tensor ops: `transpose`, `matmul`
- Fused composite op: `add_relu`

## Key Files

- `dialect.py`
  - Defines the `tensor_ops` dialect and all custom operations.
  - Uses `xdsl.irdl` to declare operands, results, and operation names.

- `ir_builder.py`
  - Builds example MLIR modules and functions using the dialect.
  - Contains demo input tensors and IR generation for 1D and 2D tensor cases.

- `passes.py`
  - Implements demonstration passes for the `tensor_ops` IR:
    - dead code elimination (DCE),
    - constant folding,
    - add + relu fusion,
    - lowering to standard `arith`, `math`, `tensor`, and `linalg` dialects.
  - Includes support for lowering `tensor_ops.transpose` and `tensor_ops.matmul` to `linalg` ops.

- `verifier.py`
  - Validates MLIR correctness and SSA structure.
  - Adds tensor shape safety checks for binary ops, transpose, and matmul.

- `main.py`
  - Runs the full example pipeline and prints human-readable summaries for each phase.

- `tests.py`
  - A small unit test suite that verifies dialect registration, IR verification, pass execution, and type safety checks.

## What this project demonstrates

- How to define a custom MLIR dialect in Python using `xdsl`.
- How to build a simple tensor computation IR programmatically.
- How to verify IR structure and types.
- How to implement optimization and transformation passes.
- How to lower custom ops into standard dialect operations.

## Requirements

- Python 3.11+
- `xdsl` package installed in the active Python environment

## Usage

Run the full pipeline:

```bash
python main.py
```

Run the unit tests:

```bash
python -m unittest tests.py
```

Run the provided shell scripts:

```bash
./build.sh
./run.sh
```

## Additional Documentation

- `DESIGN.md` — approach, architecture, and alternatives
- `IMPLEMENTATION.md` — file-level implementation and MLIR details
- `EVALUATION.md` — measurable evaluation, test coverage, and comparison


