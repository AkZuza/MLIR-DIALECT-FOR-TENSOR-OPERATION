# 🎨 Compiler Design Document: MLIR Dialect for Tensor Operations

This document describes the architectural decisions, design patterns, and engineering trade-offs behind the `tensor_ops` dialect compiler.

---

## 🎯 Project Goals

The fundamental goal of this project is to implement a fully working, cross-platform, multi-level compilation pipeline that models production-grade ML compilers (like Google's XLA, TVM, and Torch-MLIR). Specifically, it aims to:
1. **Design a Custom Dialect**: Define 9 custom operations modeling element-wise arithmetic, activations, shape-altering transpositions, and matrix multiplications.
2. **Support Dual Frontends**: Enable compiling both standard MLIR files (`.mlir`) and a restricted subset of C (`.c`).
3. **Execute a 9-Phase Pipeline**: Provide sequential passes representing parsing, SSA validation, shape checks, optimizations, lowerings, and binary compilation.
4. **Compile to Native Binaries**: Generate highly optimized machine code by producing LLVM IR assembly and invoking `clang` for object-file linking and execution.
5. **Cross-Platform Compatibility**: Provide uniform performance and compilation outputs across Windows and Linux.

---

## 🏗️ Architectural Approach

The system is structured as a decoupled, multi-level compiler. The compiler uses **xDSL** (an MLIR framework in Python) for higher-level representation and transformation, and **llvmlite** + **clang** for hardware-level code generation.

The codebase enforces a strict separation of concerns:
* **AST/IR Construction**: Programmatic builder (`ir_builder.py`) and Lexer/Parser (`parse.py`).
* **Semantic Analysis**: Static type/dimension verification (`verifier.py`).
* **Intermediate Representation (IR)**: The custom IR definitions (`dialect.py`).
* **Optimizer**: Graph optimizations, dead-code elimination, folding, and fusion passes (`passes.py`).
* **Intermediate Lowerings**: Dialect translation to standard dialects (`passes.py`) and standard to LLVM dialects (`llvm_backend.py`).
* **Back-End Codegen**: Native LLVM IR creation and wrapper-linking (`codegen.py`).

---

## ⛓️ The 9-Phase Compilation Pipeline

The pipeline processes input programs through nine distinct, serialized compiler phases:

```
Source File (main.mlir or main.c)
       │
       ├─► Phase 1: Parse ─────────► Parses source code into xDSL AST/SSA representation
       ├─► Phase 2: Verify ────────► Executes SSA correctness and static shape compatibility checks
       ├─► Phase 3: DCE ───────────► Removes unused SSA operations and dead constant definitions
       ├─► Phase 4: Fold ──────────► Performs compile-time folding of constant arithmetic (f32)
       ├─► Phase 5: Fuse ──────────► Pattern-matches add followed by relu to emit fused add_relu
       ├─► Phase 6: Lowering ──────► Lowers custom tensor_ops to standard (arith/math/linalg) dialects
       ├─► Phase 7: LLVM IR ───────► Generates raw, readable LLVM IR text (.ll) via llvmlite
       ├─► Phase 8: Compile ───────► Links LLVM IR with a C wrapper; compiles to binary via clang
       └─► Phase 9: Run ───────────► Executes native executable and prints the computed result
```

---

## 🎨 Custom Dialect Design

The `tensor_ops` dialect organizes computation into 9 operations categorized across 4 domain layers:

### 1. Element-wise Binary Operators
These operate on matching input shapes (`f32` or `tensor<...xf32>`) and return a matching output.
* `tensor_ops.add` — element-wise addition ($x + y$)
* `tensor_ops.sub` — element-wise subtraction ($x - y$)
* `tensor_ops.mul` — element-wise multiplication ($x \times y$)
* `tensor_ops.div` — element-wise division ($x \div y$)

### 2. Unary Activation Operators
Designed for neural activation functions:
* `tensor_ops.relu` — Rectified Linear Unit ($\max(x, 0)$)
* `tensor_ops.sigmoid` — Sigmoid function ($\frac{1}{1 + e^{-x}}$)

### 3. High-level Shape Operators
Operates on multidimensional matrices:
* `tensor_ops.transpose` — matrix transposition (swapping axes MxN $\rightarrow$ NxM)
* `tensor_ops.matmul` — matrix multiplication (inner product MxK $\times$ KxN $\rightarrow$ MxN)

### 4. Compiler-Generated Fused Operators
* `tensor_ops.add_relu` — composite addition + activation ($\max(lhs+rhs, 0)$)

---

## 🗺️ Dialect Lowering Map

The lowering phase translates our high-level `tensor_ops` dialect into standard, low-level MLIR dialects (`arith`, `math`, and `linalg`). This mirrors how production compilers transition from high-level graphs to low-level hardware representations.

| High-level Operator | Standard Target | Lowering Logic & Auxiliary Operations |
| :--- | :--- | :--- |
| `tensor_ops.add` | `arith.addf` | Direct translation to floating-point addition. |
| `tensor_ops.sub` | `arith.subf` | Direct translation to floating-point subtraction. |
| `tensor_ops.mul` | `arith.mulf` | Direct translation to floating-point multiplication. |
| `tensor_ops.div` | `arith.divf` | Direct translation to floating-point division. |
| `tensor_ops.relu` | `arith.maximumf` | Compiles to `arith.maximumf(val, arith.constant 0.0)`. |
| `tensor_ops.sigmoid` | `math.exp` + `arith` | $\text{sigmoid}(x) = \frac{1.0}{1.0 + \exp(-x)}$. Lowers to `arith.negf` $\rightarrow$ `math.exp` $\rightarrow$ `arith.addf(1.0)` $\rightarrow$ `arith.divf(1.0, sum)`. |
| `tensor_ops.transpose` | `linalg.transpose` | Swaps matrix axes with permutation `[1, 0]`. Inserts a zero-initialized destination tensor. |
| `tensor_ops.matmul` | `linalg.matmul` | Compiles to a matrix-multiply of inputs into a zero-initialized destination tensor. |
| `tensor_ops.add_relu` | `arith.addf` + `arith.maximumf` | Fused lowering: addition followed by maximum with `constant 0.0`. |

---

## 🛠️ Multi-level Lowering: standard $\rightarrow$ LLVM Dialect

To demonstrate the structured, multi-level nature of MLIR, the system provides a pathway (`llvm_backend.py`) for lowering lowered standard dialects (`arith`, `math`, `func`) down to the **LLVM Dialect** within the xDSL framework.

This registers the following lowering maps:
```
arith.constant  ──►  llvm.mlir.constant
arith.addf      ──►  llvm.fadd
arith.subf      ──►  llvm.fsub
arith.mulf      ──►  llvm.fmul
arith.divf      ──►  llvm.fdiv
arith.negf      ──►  llvm.fneg
arith.maximumf  ──►  llvm.call_intrinsic "llvm.maxnum.f32"
math.exp        ──►  llvm.call_intrinsic "llvm.exp.f32"
func.func       ──►  llvm.func
func.return     ──►  llvm.return
```

---

## 🧬 Dual Frontend Design

The compiler supports two entry frontends:

1. **MLIR Parser Frontend**: Uses the built-in `xdsl` parser to process `.mlir` text files, ensuring complete conformance to standard MLIR SSA graph rules.
2. **C Parser Frontend**: Implements a regular-expression tokenizing engine (`parse.py`) that reads a restricted subset of C, converts statements into `tensor_ops` dialects, builds a valid `builtin.module`, and pipes it into the rest of the optimizer.

The C frontend supports a restricted, safe subset of C:
```c
float a = 2.5;                // arith.constant
float b = add(a, 1.5);        // tensor_ops.add
float c = relu(b);            // tensor_ops.relu
float d = sigmoid(c);         // tensor_ops.sigmoid
return d;                     // func.return
```

---

## 💻 Cross-Platform Compatibility

To support uniform development across **Windows** and **Linux**, the backend incorporates a series of platform-aware features:
* **Binary Naming**: Compiles to `final.exe` on Windows and `final` (no extension) on Linux.
* **Linker Flags**: Linux builds automatically append the `-lm` flag to link against the POSIX standard math library (`libm`) for functions like `exp`. Windows builds omit this flag, as the MSVC runtime library handles these intrinsics natively.
* **Temporary Directories**: Utilizes Python's `tempfile.TemporaryDirectory()` to compile object files in memory-mapped disk locations, leaving the project workspace clean.

---

## 🔄 Alternatives Considered & Trade-Offs

### 1. Python xDSL vs. C++ LLVM/MLIR
* **Decision**: Python `xDSL` framework.
* **Rationale**: Compiling the official LLVM/MLIR C++ suite requires a multi-gigabyte build and significant CPU hours. xDSL enables the exact same dialect definition, pattern-rewriting, SSA graph manipulation, and verification concepts in pure, lightweight Python.
* **Trade-off**: Slightly slower compiler-pass performance, which is negligible for our compilation workloads.

### 2. llvmlite Code Generation vs. Raw LLVM Dialect Serialization
* **Decision**: We use both! `llvm_backend.py` lowers standard IR to the xDSL `llvm` dialect to demonstrate MLIR-to-MLIR conversion. `codegen.py` translates the code directly into machine-level LLVM assembly text (.ll) using `llvmlite` to enable linking into a working binary.
* **Rationale**: Serializing the xDSL `llvm` dialect into raw text and feeding it into a native LLVM assembler (`llc`) would require the user to have a complete, system-wide LLVM binary toolchain installed. Using `llvmlite` + `clang` provides the perfect middle-ground: robust, native execution with minimal system dependencies.

### 3. Scalar vs. Multidimensional Codegen
* **Decision**: The execution/codegen pipeline handles scalar `f32` operations, while the IR verification and optimization passes support full multidimensional `tensor<...xf32>` structures.
* **Rationale**: Multi-dimensional tensor codegen on hardware requires full memory buffer allocation, index coordinate mapping, and bufferization passes. Focusing codegen on scalar activation pipelines keeps the back-end compiler code highly readable and clean, while allowing advanced shape safety checks to be demonstrated at the IR level.
