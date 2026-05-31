# STEPS — How to Run This Project

## What This Project Does

This project implements a custom MLIR dialect called `tensor_ops` from scratch in
Python, using the **xDSL** framework. It reads a source file (`main.mlir`), runs
the full compiler pipeline, and produces a native executable called `final`.

```
main.mlir  (your source code — edit this)
     │
     ▼  Phase 1  Parse
     │  Phase 2  Verify
     │  Phase 3  Dead Code Elimination
     │  Phase 4  Constant Folding
     │  Phase 5  Op Fusion
     │  Phase 6  Lowering  (tensor_ops → arith + math)
     │  Phase 7  LLVM IR   (llvmlite codegen)
     │  Phase 8  Compile   (clang → object + link)
     ▼
  ./final  (native executable — run it)
```

---

## Prerequisites

**Python 3.12** and these packages (already installed):

| Package  | Version | Purpose |
|----------|---------|---------|
| xdsl     | 0.65.0  | MLIR framework in Python |
| llvmlite | 0.47.0  | LLVM IR generation and compilation |

You also need **clang** on your system (`clang --version` to check).

---

## Setup — Run Once

```bash
cd /home/akzuza/dev/MLIR-DIALECT-FOR-TENSOR-OPERATION

# activate the virtual environment (if not already active)
source venv/bin/activate
```

If packages are missing:
```bash
pip install xdsl llvmlite
```

---

## The Two Files You Interact With

| File | What it is |
|------|-----------|
| `main.mlir` | **Your source code.** Edit this to change the computation. |
| `main.py`   | **The compiler.** Do not edit this unless adding new ops. |

---

## How to Run

### Basic run

```bash
python main.py
```

Reads `main.mlir`, runs all 9 phases, writes `./final`, and prints the result.

### Run with a different source file

```bash
python main.py other.mlir
```

### Execute the compiled binary directly

```bash
./final
```

---

## What Each Phase Does

When you run `python main.py` you will see 9 phases printed:

| Phase | Name | What happens |
|-------|------|-------------|
| 1 | Parse | `main.mlir` is read and turned into an in-memory MLIR module |
| 2 | Verify | Checks that all SSA values are defined before use and types match |
| 3 | Dead Code Elimination | Removes any ops whose results are never used |
| 4 | Constant Folding | `mul(2.0, 1.5)` → `constant 3.0` evaluated at compile time |
| 5 | Op Fusion | `add` immediately followed by `relu` merged into one `add_relu` op |
| 6 | Lowering | All `tensor_ops.*` ops replaced by standard `arith.*`/`math.*` ops |
| 7 | LLVM IR | The arith ops are translated to LLVM IR text (`.ll` format) |
| 8 | Compile | llvmlite compiles to an ELF object; clang links it into `./final` |
| 9 | Run | `./final` is executed and the result is printed |

---

## The Source File: main.mlir

This is the file you edit. The default program is a single-neuron forward pass:

```mlir
builtin.module {
  func.func @forward() -> f32 {
    %inp    = arith.constant 2.000000e+00 : f32
    %weight = arith.constant 1.500000e+00 : f32
    %bias   = arith.constant 5.000000e-01 : f32
    %mul    = "tensor_ops.mul"(%inp, %weight) : (f32, f32) -> f32
    %act    = "tensor_ops.relu"(%mul) : (f32) -> f32
    %out    = "tensor_ops.add"(%act, %bias) : (f32, f32) -> f32
    func.return %out : f32
  }
}
```

This computes `relu(2.0 × 1.5) + 0.5 = 3.5`.

### Rules for writing main.mlir

1. The module must have exactly one function named `@forward` that returns `f32`.
2. Constants use `arith.constant <value>e+00 : f32` (scientific notation).
3. Custom ops use the quoted form `"tensor_ops.op"(args) : (types) -> f32`.
4. Only scalar `f32` values — no tensor types in the codegen path.

### Available ops

| Op | Syntax | Computes |
|----|--------|---------|
| add | `"tensor_ops.add"(%a, %b) : (f32, f32) -> f32` | a + b |
| sub | `"tensor_ops.sub"(%a, %b) : (f32, f32) -> f32` | a - b |
| mul | `"tensor_ops.mul"(%a, %b) : (f32, f32) -> f32` | a × b |
| div | `"tensor_ops.div"(%a, %b) : (f32, f32) -> f32` | a ÷ b |
| relu | `"tensor_ops.relu"(%x) : (f32) -> f32` | max(x, 0) |
| sigmoid | `"tensor_ops.sigmoid"(%x) : (f32) -> f32` | 1 / (1 + e^−x) |

### Example: change the inputs

Open `main.mlir` and change the constant values:

```mlir
%inp    = arith.constant 3.000000e+00 : f32   // was 2.0
%weight = arith.constant 2.000000e+00 : f32   // was 1.5
%bias   = arith.constant 1.000000e+00 : f32   // was 0.5
```

Then re-run:
```bash
python main.py
./final
# prints 7.0  (relu(3.0 × 2.0) + 1.0)
```

### Example: compute sigmoid instead

Replace the entire function body:

```mlir
func.func @forward() -> f32 {
  %x   = arith.constant 0.000000e+00 : f32
  %out = "tensor_ops.sigmoid"(%x) : (f32) -> f32
  func.return %out : f32
}
```

```bash
python main.py
./final
# prints 0.500000  (sigmoid(0) = 0.5)
```

### Example: add then relu (triggers op fusion)

```mlir
func.func @forward() -> f32 {
  %a   = arith.constant 3.000000e+00 : f32
  %b   = arith.constant 4.000000e+00 : f32
  %sum = "tensor_ops.add"(%a, %b) : (f32, f32) -> f32
  %out = "tensor_ops.relu"(%sum) : (f32) -> f32
  func.return %out : f32
}
```

Phase 5 will fuse `add + relu` into a single `add_relu` op before lowering.

```bash
python main.py
./final
# prints 7.000000
```

---

## All Runnable Commands

```bash
# Main compiler — reads main.mlir, produces ./final
python main.py

# Use a different source file
python main.py my_program.mlir

# Run the compiled binary directly
./final

# End-to-end executable tests (22 tests)
python tests/test_llvm_codegen.py

# Dialect / passes / verifier unit tests
python test_demo.py

# Individual stage examples
python example/01_dialect.py    # dialect registration
python example/02_ir_build.py   # IR generation
python example/03_verify.py     # verification
python example/04_passes.py     # optimization passes
python example/05_lower.py      # lowering pass
python example/06_llvm.py       # LLVM dialect output
```

---

## Where to Modify the Compiler Itself

### Add a new op to the dialect

**File: `dialect.py`** — add a new class:

```python
@irdl_op_definition
class TensorAbsOp(IRDLOperation):
    name = "tensor_ops.abs"
    inp = operand_def()
    res = result_def()
    def __init__(self, inp: SSAValue):
        super().__init__(operands=[inp], result_types=[inp.type])
```

Register it at the bottom of `dialect.py`:

```python
class TensorOpsDialect(Dialect):
    operations = [
        ...,
        TensorAbsOp,   # add here
    ]
```

### Add a lowering rule for the new op

**File: `passes.py`** — add a `RewritePattern`:

```python
class LowerTensorAbs(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: TensorAbsOp, rewriter: PatternRewriter):
        neg = NegfOp(op.inp)
        abs_val = MaximumfOp(op.inp, neg.result)
        rewriter.insert_op(neg, InsertPoint.before(op))
        rewriter.replace_op(op, abs_val)
```

Then add `LowerTensorAbs()` to the pattern list in **Phase 6** of `main.py`.

### Add an LLVM codegen rule

**File: `codegen.py`** — inside `LLVMCodegen._translate_op`:

```python
elif isinstance(op, arith_dialect.SomethingNewOp):
    val_map[op.result] = builder.some_llvm_instruction(val_map[op.operand])
```

---

## File Map

```
main.mlir             ← YOUR SOURCE CODE (edit this)
main.py               ← compiler entry point (runs all 9 phases)

dialect.py            — defines the 9 custom tensor_ops operations
ir_builder.py         — helpers for building MLIR IR programmatically
verifier.py           — shape-checking utilities
passes.py             — all optimization and lowering passes
llvm_backend.py       — lowers arith ops to LLVM dialect (xDSL side)
codegen.py            — arith ops → llvmlite IR → object → executable

example/
  01_dialect.py       — dialect registration only
  02_ir_build.py      — IR generation only
  03_verify.py        — verification only
  04_passes.py        — optimization passes only
  05_lower.py         — lowering pass only
  06_llvm.py          — LLVM dialect lowering only

tests/
  test_llvm_codegen.py  — 22 end-to-end tests (source → executable)
test_demo.py            — dialect, passes, and verifier unit tests
```
