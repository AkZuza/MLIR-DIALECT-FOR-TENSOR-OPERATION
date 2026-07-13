# 🚀 MLIR Dialect for Tensor Operations

A complete, state-of-the-art compiler pipeline that implements a custom MLIR dialect named `tensor_ops` using the **xDSL** Python IR framework, lowers it through standard dialects, translates it to LLVM IR using **llvmlite**, and compiles it into a **native, cross-platform executable** via **clang**.

Designed to showcase the fundamental concepts of modern ML compilation pipelines (like TensorFlow XLA and PyTorch TorchScript/TorchMLIR), this project demonstrates a highly robust, dual-frontend, 9-phase compiler from high-level mathematical specifications down to machine code.

---

## 🏗️ Architecture & Compilation Pipeline

This compiler operates on a **9-phase structured pipeline** that cleanly orchestrates parsing, optimization, lowering, and native code generation.

```
                  [ MLIR Frontend (.mlir) ]             [ C Frontend (.c) ]
                              │                                  │
                              │ (main.py)                        │ (parse.py)
                              └─────────────────┬────────────────┘
                                                │
                                                ▼
       Phase 1: Parse .................... Reads source into in-memory xDSL MLIR module
                                                │
                                                ▼
       Phase 2: Verify ................... Validates SSA structure and type safety checks
                                                │
                                                ▼
       Phase 3: DCE ...................... Removes dead operations and unused constants
                                                │
                                                ▼
       Phase 4: Constant Fold ............ Evaluates constant f32 operations at compile time
                                                │
                                                ▼
       Phase 5: Op Fusion ................ Merges adjacent (add -> relu) into fused add_relu
                                                │
                                                ▼
       Phase 6: Lowering ................. Translates high-level custom ops to standard MLIR
                                           (tensor_ops.* -> arith.* / math.* / linalg.*)
                                                │
                                                ▼
       Phase 7: LLVM IR Codegen .......... Emits LLVM IR assembly using llvmlite
                                                │
                                                ▼
       Phase 8: Compile & Link ........... Clang compiles .ll + C wrapper -> native binary
                                                │
                                                ▼
       Phase 9: Run ...................... Executes compiled binary and returns float
```

---

## 🗃️ Codebase & File Structure

The project has a modular, clean structure separating the dialect definition, optimizations, lowering, codegen, examples, and tests:

```
ROOT
├── main.py               — MLIR frontend: parses .mlir, runs 9-phase pipeline, compiles to executable
├── parse.py              — C frontend: parses restricted C subset -> tensor_ops MLIR -> executable
├── dialect.py            — Custom tensor_ops dialect: 9 operations across 4 categories
├── ir_builder.py         — Programmatic IR construction helpers and 7 demonstration pipelines
├── passes.py             — Optimization and lowering passes (DCE, Constant Folding, Op Fusion, Lowering)
├── codegen.py            — llvmlite LLVM IR generation and cross-platform clang compilation driver
├── llvm_backend.py       — MLIR-to-MLIR lowering from standard arith/math -> LLVM dialect
├── verifier.py           — Custom IR verification and static shape/dimension safety checker
├── main.mlir             — Default MLIR source program (single-neuron forward pass representation)
├── main.c                — Default C source program (equivalent restricted C program)
├── tests.py              — Smoke test suite validating compiler components and pipelines
├── test_demo.py          — Extensive targeted feature tests (31 unit tests)
├── build.sh              — Cross-platform shell script for compiling sources and running all test suites
├── run.sh                — Cross-platform execution script for compiling main.mlir
├── .gitignore            — Git exclusion settings
│
├── example/              — Stage-by-stage demo scripts (ideal for live presentations)
│   ├── 01_dialect.py     — Dialect registration demo
│   ├── 02_ir_build.py    — Programmatic SSA IR construction demo
│   ├── 03_verify.py      — Static verification and shape checking demo
│   ├── 04_passes.py      — DCE, constant folding, and op fusion demo
│   ├── 05_lower.py       — Dialect lowering to standard MLIR dialects demo
│   ├── 06_llvm.py        — xDSL LLVM dialect lowering demo
│   └── c/                — C frontend example programs (python parse.py example/c/<file>.c)
│       ├── 01_neuron.c              — single neuron with infix expressions
│       ├── 02_expressions.c         — precedence, parentheses, unary minus, reassignment
│       ├── 03_matrix_elementwise.c  — elementwise matrix math + scalar broadcast
│       ├── 04_matmul.c              — matrix multiplication returning a matrix
│       ├── 05_transpose.c           — transpose feeding a matmul (Gram matrix)
│       ├── 06_mlp_forward.c         — complete 2-layer MLP forward pass
│       ├── 07_vectors.c             — 1-D vectors: elementwise math and broadcast
│       └── 08_optimizer_passes.c    — DCE, constant folding, and fusion in action
│
├── tests/                — Advanced verification infrastructure
│   ├── driver.py         — Generic MLIR test driver (reads .mlir, runs custom passes, prints output)
│   ├── test_c_frontend.py   — 53 C frontend tests (expressions, matrices, passes, examples, error diagnostics)
│   ├── test_llvm_codegen.py — 23 end-to-end integration tests (source code -> compiled execution)
│   └── mlir/             — 9 specialized MLIR test programs
│       ├── add_relu.mlir, constant_fold.mlir, dce.mlir, forward_pass.mlir, fusion.mlir,
│       ├── matmul.mlir, sigmoid.mlir, sub_mul_div.mlir, transpose.mlir
│
└── build/                — Auto-generated compilation artifacts (gitignored)
    └── <fn_name>/
        ├── out.ll        — Generated LLVM assembly language text
        ├── out.o         — Object file
        ├── main.c        — Generated C entry point wrapper
        └── out(.exe)     — Linked native executable binary
```

---

## 🎨 The Custom Dialect (`tensor_ops`)

The `tensor_ops` dialect is defined programmatically in [dialect.py](file:///c:/projects/MLIR%203/MLIR-DIALECT-FOR-TENSOR-OPERATION/dialect.py) using the `xdsl` framework. It declares 9 operations across 4 categories:

### 1. Binary Operations
Element-wise scalar/tensor ops that accept two `f32` or `tensor<...xf32>` inputs and return a result of the same type:
* `tensor_ops.add` — element-wise addition
* `tensor_ops.sub` — element-wise subtraction
* `tensor_ops.mul` — element-wise multiplication
* `tensor_ops.div` — element-wise division

### 2. Unary Activation Operations
Non-linear activation functions commonly used in Neural Networks:
* `tensor_ops.relu` — Rectified Linear Unit activation: $f(x) = \max(x, 0)$
* `tensor_ops.sigmoid` — Logistic sigmoid activation: $f(x) = \frac{1}{1 + e^{-x}}$

### 3. 2D Tensor Shape Operations
High-level multidimensional operators:
* `tensor_ops.transpose` — transposes a 2D tensor: `tensor<MxNxf32>` $\rightarrow$ `tensor<NxMxf32>`
* `tensor_ops.matmul` — matrix multiplication: `tensor<MxKxf32>` $\times$ `tensor<KxNxf32>` $\rightarrow$ `tensor<MxNxf32>`

### 4. Fused Operations
An optimized composite operator produced dynamically by compiler passes:
* `tensor_ops.add_relu` — fused element-wise addition and ReLU: $f(a, b) = \max(a + b, 0)$

---

## ⚙️ Prerequisites & Verification

### Prerequisites & Host Requirements
* **Python 3.11+**
* **LLVM Clang Compiler**: A working installation of the `clang` compiler is required during Phase 8 to assemble and link the generated LLVM IR text and C wrapper into native executables.
  * To verify if `clang` is installed and registered in your system PATH, open a terminal and run:
    ```bash
    clang --version
    ```
    If not installed, install it using your platform's package manager:
    * **Windows**: Install via winget (`winget install LLVM.LLVM`) or download the LLVM installer from LLVM's official GitHub releases.
    * **Ubuntu/Debian**: Run `sudo apt-get update && sudo apt-get install clang`
    * **macOS**: Install Xcode Command Line Tools by running `xcode-select --install`
* **Required Libraries** (automatically verified and compiled):
  * `xdsl` (0.65.0+) — Python MLIR framework
  * `llvmlite` (0.47.0+) — Python LLVM IR binding library

### Quick Build & Test Execution
Run the robust, cross-platform build script to verify your setup, check source syntax, and run the entire test suite (~110 automated tests):

```bash
# On Linux, macOS, WSL, or Windows (Git Bash/PowerShell)
./build.sh
```

---

## 🚀 Running the Compiler Frontends

### 1. MLIR Frontend
The MLIR frontend compiles a `.mlir` source file. The default source is [main.mlir](file:///c:/projects/MLIR%203/MLIR-DIALECT-FOR-TENSOR-OPERATION/main.mlir), representing a single neural layer:

```bash
# Run the default pipeline
python main.py

# Or run using the cross-platform shell script
./run.sh

# Or compile a custom MLIR file
python main.py tests/mlir/matmul.mlir
```

### 2. C Frontend
The C frontend reads a restricted C subset, parses it with a tokenizer + recursive-descent parser, translates it into `tensor_ops` MLIR, and runs the entire 9-phase compilation pipeline:

```bash
# Compile and execute a C source file
python parse.py main.c

# Or any of the ready-made examples
python parse.py example/c/06_mlp_forward.c
```

The supported C subset covers traditional C expressions and constant-shaped float matrices:

```c
float forward() {
    float x = 3.0;
    float y = -x * 2.0 + 10.0;                  // infix precedence, unary minus
    y = y / (1.0 + 1.0);                        // parentheses, reassignment

    float A[2][3] = {{1, 2, 3}, {4, 5, 6}};     // 2-D matrix literals
    float T[3][2] = transpose(A);               // transpose
    float G[3][3] = matmul(T, A);               // matrix multiplication
    float H[3][3] = relu(G * 0.1 - y);          // elementwise + scalar broadcast
    return H;                                   // scalar or matrix return
}
```

Notes:
* `+ - * /` on two same-shape matrices are elementwise; a scalar operand broadcasts (e.g. `A * 2.0`).
* `relu` / `sigmoid` apply elementwise to matrices.
* Matrix initializer elements may be scalar expressions: `{{x, x * 2.0}, {0, 1}}`.
* Shape errors (mismatched elementwise shapes, bad `matmul` dimensions, wrong initializer counts) are caught at parse time with line numbers.
* The result of the compiled binary is shown in a clearly marked `PROGRAM OUTPUT` banner in Phase 9.

#### Compilation & Execution Artifacts
When you compile a C source file, the compiler writes output artifacts inside the `build/<function_name>/` directory. For `main.c`, the function is named `forward`, so the compiler creates the directory `build/forward/` containing:
* `out.ll` — The target LLVM IR assembly language text generated by Phase 7.
* `main.c` — The target C entry point wrapper which calls your compiled function.
* `out.o` — The compiled object file.
* `out` / `out.exe` — The linked, native executable binary.

#### Manual Binary Execution
While the compiler automatically runs the compiled executable in Phase 9, you can manually execute the compiled native binary from your shell at any time:
* **Windows (PowerShell or CMD)**:
  ```powershell
  .\build\forward\out.exe
  ```
* **Linux / WSL / macOS**:
  ```bash
  ./build/forward/out
  ```

---

## 🧪 Comprehensive Test Suites

This project features rigorous testing to guarantee reliability across different host operating systems (Windows and Linux):

1. **Smoke Tests** (`tests.py`): Quick verification of dialect structure, verifier checks, and pipeline runs.
   ```bash
   python -m unittest tests.py
   ```
2. **Targeted Feature Tests** (`test_demo.py`): 31 assertions validating dialect registration, SSA graph generation, constant folding math, shape-safety verification, and op-fusion rewrites.
   ```bash
   python test_demo.py
   ```
3. **End-to-End Codegen Integration Tests** (`tests/test_llvm_codegen.py`): 23 tests verifying that high-level MLIR/C sources successfully compile to native executables and return mathematically exact float results.
   ```bash
   python tests/test_llvm_codegen.py
   ```
4. **C Frontend Tests** (`tests/test_c_frontend.py`): 53 tests covering the expression parser (precedence, parentheses, reassignment), matrix operations (elementwise, broadcast, matmul, transpose), optimizer passes (DCE, folding, fusion), the exact output of every `example/c/*.c` program, and 22 negative tests asserting that malformed programs (syntax errors, bad shapes, wrong arity, illegal assignments) are rejected with precise line-numbered diagnostics.
   ```bash
   python tests/test_c_frontend.py
   ```

---

## 📖 Guided Documentation

To explore the architecture and implementation in deeper detail, refer to the following comprehensive guides:
* [BUILD_AND_RUN.md](BUILD_AND_RUN.md) — Practical setup, build, run, and test guide with a full catalog of example programs and expected outputs.
* [DESIGN.md](file:///c:/projects/MLIR%203/MLIR-DIALECT-FOR-TENSOR-OPERATION/DESIGN.md) — Detailed compiler design decisions, lowering tables, and platform compatibility.
* [IMPLEMENTATION.md](file:///c:/projects/MLIR%203/MLIR-DIALECT-FOR-TENSOR-OPERATION/IMPLEMENTATION.md) — Deep dive into class structures, pattern rewrites, regex parsers, and LLVM backend mappings.
* [EVALUATION.md](file:///c:/projects/MLIR%203/MLIR-DIALECT-FOR-TENSOR-OPERATION/EVALUATION.md) — Metrics, manual and automated verification plans, and comparative analysis against baselines.
* [PRESENTATION.md](file:///c:/projects/MLIR%203/MLIR-DIALECT-FOR-TENSOR-OPERATION/PRESENTATION.md) — Step-by-step visual demonstration guide, perfect for showcases and live slide-based explanations.
* [STEPS.md](file:///c:/projects/MLIR%203/MLIR-DIALECT-FOR-TENSOR-OPERATION/STEPS.md) — Step-by-step tutorial on compiling custom code and extending the compiler dialect.
