# 🛠️ Build & Run Guide

A practical, step-by-step guide to setting up, building, running, and testing the `tensor_ops` compiler. For architecture details see [DESIGN.md](DESIGN.md) and [IMPLEMENTATION.md](IMPLEMENTATION.md).

---

## 1. Prerequisites

| Requirement | Version | Check with |
|---|---|---|
| Python | 3.11+ | `python3 --version` |
| clang | any recent | `clang --version` |
| xdsl (pip) | ≥ 0.65.0 | installed in step 2 |
| llvmlite (pip) | ≥ 0.47.0 | installed in step 2 |

Installing clang if missing:

* **Ubuntu / Debian / WSL**: `sudo apt-get update && sudo apt-get install clang`
* **macOS**: `xcode-select --install`
* **Windows**: `winget install LLVM.LLVM` (ensure `clang` is on your `PATH`)

> clang is only needed in Phase 8, to assemble the generated LLVM IR and link it with the C entry-point wrapper into a native executable.

## 2. Setup

From the repository root:

```bash
# Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate          # Linux / macOS / WSL / Git Bash
# venv\Scripts\activate           # Windows PowerShell / CMD

# Install the Python dependencies
pip install -r requirements.txt
```

## 3. Build & verify everything

One command compiles every source file and runs all four test suites (~110 tests):

```bash
./build.sh        # or:  bash build.sh
```

Expected final line:

```
 [SUCCESS] All build compilation and unit tests passed successfully!
```

`build.sh` auto-activates `venv/` if it exists, so it also works from a fresh shell.

## 4. Run a program

The compiler has **two frontends**. Both run the same 9-phase pipeline (parse → verify → DCE → constant fold → op fusion → lowering → LLVM IR → clang → run) and print each phase's IR as they go. The final numeric result of the compiled binary appears in a clearly marked banner:

```
  ****************************************************************
  *                        PROGRAM OUTPUT                        *
  ****************************************************************
  * [ 58.000000  64.000000 ]                                     *
  * [ 139.000000  154.000000 ]                                   *
  ****************************************************************
```

### 4a. C frontend (`parse.py`)

Compiles a restricted C subset — infix expressions, scalars, and constant-shaped float matrices:

```bash
python parse.py main.c                        # default program
python parse.py example/c/04_matmul.c         # any example
python parse.py path/to/your_program.c        # your own program
```

Artifacts land in `build/<function_name>/`: `out.ll` (LLVM IR), `main.c` (generated entry-point wrapper), and `out` / `out.exe` (the native executable, runnable directly: `./build/forward/out`).

### 4b. MLIR frontend (`main.py`)

Compiles a `.mlir` file written in the `tensor_ops` dialect:

```bash
python main.py                                # default: main.mlir  ->  ./final
python main.py tests/mlir/matmul.mlir         # any MLIR test program
```

## 5. Example programs

### C examples (`example/c/`) — run with `python parse.py <file>`

| Example | Demonstrates | Expected output |
|---|---|---|
| `01_neuron.c` | Single neuron `relu(x*w) + b`, constant folding, op fusion | `3.500000` |
| `02_expressions.c` | Precedence, parentheses, unary minus, reassignment | `6.000000` |
| `03_matrix_elementwise.c` | Elementwise `A + B`, `A * B`, scalar broadcast, `relu` on a matrix | `[15.5, 9] / [13.5, 182]` |
| `04_matmul.c` | `matmul(A, B)` with a matrix return | `[58, 64] / [139, 154]` |
| `05_transpose.c` | `transpose(A)` feeding `matmul` (Gram matrix AᵀA) | 3×3 matrix `[17..45]` |
| `06_mlp_forward.c` | Full 2-layer MLP: `sigmoid(relu(x@W1+b1)@W2+b2)` | `[0.924142]` |
| `07_vectors.c` | 1-D vectors, elementwise math, broadcast | `[1.5, 1, 2.5, 1]` |
| `08_optimizer_passes.c` | DCE, constant folding, and add+relu fusion visible in the phase logs | `[0, 12, 27]` |

Every example's header comment shows the full hand-worked math, and `tests/test_c_frontend.py` verifies each one's exact output automatically.

### MLIR test programs (`tests/mlir/`) — run with `python main.py <file>`

`add_relu.mlir`, `constant_fold.mlir`, `dce.mlir`, `forward_pass.mlir`, `fusion.mlir`, `matmul.mlir`, `sigmoid.mlir`, `sub_mul_div.mlir`, `transpose.mlir`

### Python stage demos (`example/*.py`) — one pipeline stage each

```bash
python example/01_dialect.py      # dialect registration
python example/02_ir_build.py     # programmatic SSA IR construction
python example/03_verify.py       # verification + shape checking
python example/04_passes.py       # DCE, folding, fusion
python example/05_lower.py        # lowering to standard dialects
python example/06_llvm.py         # xDSL LLVM-dialect lowering
```

## 6. Writing your own C program

```c
float forward() {
    float x = 3.0;
    float y = -x * 2.0 + 10.0;                  // infix precedence, unary minus
    y = y / (1.0 + 1.0);                        // parentheses, reassignment

    float A[2][3] = {{1, 2, 3}, {4, 5, 6}};     // 2-D matrix literal
    float v[3]    = {1, 2, 3};                  // 1-D vector literal
    float T[3][2] = transpose(A);               // transpose
    float G[3][3] = matmul(T, A);               // matrix multiplication
    float H[3][3] = relu(G * 0.1 - y);          // elementwise + scalar broadcast
    return H;                                   // scalar or matrix return
}
```

Language rules:

* One function of the form `float <name>() { ... }`; statements end with `;` and may span lines.
* Types: scalar `float`, and constant-shaped `float[N]` / `float[R][C]` matrices.
* Operators: `+ - * /` (elementwise on same-shape matrices; scalars broadcast), unary `-`.
* Calls: `relu(e)`, `sigmoid(e)` (scalar or matrix), `matmul(A, B)`, `transpose(A)`, plus legacy `add/sub/mul/div(a, b)`.
* Matrix initializer elements may be scalar expressions: `{{x, x * 2.0}, {0, 1}}`.
* `//`, `/* */` comments and `#`-preprocessor lines are ignored.
* No ints, pointers, loops, or conditionals.

Errors are reported at parse time with line numbers, e.g.:

```
[ERROR] line 4: shape mismatch for '+': [2, 2] vs [2, 3]
[ERROR] line 3: matmul() inner dimensions disagree: (2x3) @ (2x3)
```

## 7. Test suites

```bash
python -m unittest tests.py            # 5 smoke tests: dialect, verifier, pipelines
python test_demo.py                    # 31 targeted feature tests
python tests/test_llvm_codegen.py      # 23 end-to-end codegen tests (MLIR -> binary)
python tests/test_c_frontend.py        # 53 C frontend tests (expressions, matrices,
                                       #   passes, all examples, error diagnostics)
```

Or all at once via `./build.sh`.

## 8. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `clang: command not found` | Install clang (section 1) and ensure it is on `PATH`. |
| `ModuleNotFoundError: xdsl` | The venv is not active — `source venv/bin/activate` first. |
| `undefined reference to 'expf'` | Linker missing libm; both frontends pass `-lm` on Linux automatically — make sure you are on the current code. |
| `[ERROR] line N: ...` from parse.py | A diagnosed source error — the message names the construct and line. |
| Windows: garbled box characters | Use Windows Terminal or Git Bash (UTF-8); the output banner itself is plain ASCII. |
