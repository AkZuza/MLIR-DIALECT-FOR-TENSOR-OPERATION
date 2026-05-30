# Implementation Details

## File structure

- `dialect.py` — custom `tensor_ops` dialect definition using `xdsl.irdl`
- `ir_builder.py` — builds demo IR functions and modules
- `passes.py` — optimization and lowering pass implementations
- `verifier.py` — IR verification and shape safety checking
- `main.py` — pipeline driver and summary output
- `tests.py` — unit tests covering project functionality

## Dialect definitions

`dialect.py` declares the custom dialect and operations with:

- `TensorAddOp`, `TensorSubOp`, `TensorMulOp`, `TensorDivOp`
- `TensorReluOp`, `TensorSigmoidOp`
- `TensorTransposeOp`, `TensorMatmulOp`
- `TensorAddReluOp`

The dialect registers operations via a `Dialect` subclass and exposes them to the rest of the pipeline.

## IR construction

`ir_builder.py` constructs example MLIR modules using `xdsl` operations and constants. It creates:

- 1D tensor functions for add, sub, mul, div, relu, sigmoid
- 2D tensor functions for transpose and matmul
- a full pipeline demo function combining multiple ops

## Verification and shape checking

`verifier.py` verifies the IR and performs custom shape checks for:

- elementwise binary operations
- transpose shape correctness
- matmul shape compatibility

If any shape mismatch exists, the verifier reports it clearly.

## Passes and lowering

`passes.py` includes:

- dead code elimination (DCE)
- constant folding for compile-time tensor ops
- op fusion for `add` followed by `relu`
- lowering from `tensor_ops` to `arith`, `math`, `tensor`, and `linalg`

Lowering uses `linalg.transpose` and `linalg.matmul` for 2D tensor operations.

## Driver pipeline

`main.py` orchestrates the demo pipeline, printing each phase and the final summary. It constructs test IR, runs verification, applies transformations, and displays the final lowered form.
