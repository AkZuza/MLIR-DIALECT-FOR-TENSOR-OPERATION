# Design Document

## Project Goal

Build a small custom MLIR dialect for tensor operations and demonstrate a compiler pipeline that:

- defines the dialect and operations,
- constructs IR examples,
- validates IR structure and operand shapes,
- performs simple optimization passes,
- lowers the custom dialect into standard `xdsl` dialects.

## Approach

The project uses `xdsl` and MLIR-style concepts in Python. It separates concerns into:

- dialect definition (`dialect.py`)
- IR construction (`ir_builder.py`)
- verification and shape checks (`verifier.py`)
- optimization passes and lowering (`passes.py`)
- driver pipeline (`main.py`)

## Architecture

The compiler pipeline is organized into phases:

1. Dialect registration
2. IR generation
3. IR verification
4. Dead code elimination
5. Constant folding
6. Operation fusion
7. Lowering to standard dialects

Each phase is implemented as an independent demo function, which keeps the pipeline easy to understand and extend.

## Custom Dialect Design

The `tensor_ops` dialect contains:

- binary operators: `add`, `sub`, `mul`, `div`
- unary operators: `relu`, `sigmoid`
- 2D operators: `transpose`, `matmul`
- fused operator: `add_relu`

The dialect uses `xdsl.irdl` to define operand/result structure and create high-level IR operations.

## Alternatives Considered

- Using only standard MLIR dialects without a custom dialect. This would simplify implementation but would not demonstrate custom dialect design.
- Building a more complete type system with static tensor shape inference. The current design focuses on a minimal shape safety checker instead.
- Implementing lowering directly to `arith` and `tensor` without `linalg`. Using `linalg` is more appropriate for `transpose` and `matmul`.

## Trade-offs

- Simplicity over completeness: the dialect supports a small, easy-to-understand operation set.
- Demonstration focus: the project is designed to show compiler phases rather than production-level code generation.

## Scope

This repository is a prototype and educational example. It is intentionally light on runtime execution and focuses on IR transformation, verification, and lowering.
