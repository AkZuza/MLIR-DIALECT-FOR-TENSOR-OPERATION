# 🛠️ Compiler Implementation Notes: MLIR Dialect for Tensor Operations

This document provides a detailed walkthrough of the codebase, focusing on classes, pattern-matching rules, compiler passes, and native codegen drivers.

---

## 🗃️ Codebase Architecture

The compiler implementation is structured as follows:

```
                  ┌─────────────────────────────────────────┐
                  │          [ MLIR / C Frontends ]         │
                  │             main.py / parse.py          │
                  └────────────────────┬────────────────────┘
                                       ▼
                  ┌─────────────────────────────────────────┐
                  │    [ Custom Dialect & Shape Engine ]    │
                  │         dialect.py / verifier.py        │
                  └────────────────────┬────────────────────┘
                                       ▼
                  ┌─────────────────────────────────────────┐
                  │      [ Optimization & Lowering Passes ] │
                  │                passes.py                │
                  └────────────────────┬────────────────────┘
                                       ▼
                  ┌─────────────────────────────────────────┐
                  │       [ Hardware Code Generation ]      │
                  │       codegen.py / llvm_backend.py      │
                  └─────────────────────────────────────────┘
```

---

## 🎨 1. The Custom Dialect: `dialect.py`

Custom operations are defined in [dialect.py](file:///c:/projects/MLIR%203/MLIR-DIALECT-FOR-TENSOR-OPERATION/dialect.py) using `xdsl.irdl` decorators.

### IRDL Operation Definition
Each operation inherits from `IRDLOperation`. We use `@irdl_op_definition` to register the operation name in standard MLIR format (e.g. `tensor_ops.add`).
* Operands are declared with `operand_def()`.
* Results are declared with `result_def()`.

For example, `TensorAddOp` is defined as:
```python
@irdl_op_definition
class TensorAddOp(IRDLOperation):
    name = "tensor_ops.add"
    lhs = operand_def()
    rhs = operand_def()
    res = result_def()

    def __init__(self, lhs: SSAValue, rhs: SSAValue):
        super().__init__(operands=[lhs, rhs], result_types=[lhs.type])
```
During instantiation, `result_types` is set to `lhs.type` to ensure that types propagate correctly.

### Dialect Registration Class
The `TensorOpsDialect` subclass registers these operations so that the `xdsl` parser can recognize them:
```python
class TensorOpsDialect(Dialect):
    name = "tensor_ops"
    operations = [
        TensorAddOp, TensorSubOp, TensorMulOp, TensorDivOp,
        TensorReluOp, TensorSigmoidOp,
        TensorTransposeOp, TensorMatmulOp,
        TensorAddReluOp,
    ]
```

---

## 🏗️ 2. Programmatic IR Construction: `ir_builder.py`

[ir_builder.py](file:///c:/projects/MLIR%203/MLIR-DIALECT-FOR-TENSOR-OPERATION/ir_builder.py) provides helpers to build MLIR modules programmatically, which is useful for testing without parsing files.

* **Context Initialization (`build_context`)**: Creates an `xdsl.ir.Context` and loads six dialects: `builtin`, `arith`, `func`, `tensor`, `math`, and our custom `tensor_ops`.
* **Tensor Helpers**: `make_tensor_1d` and `make_tensor_2d` dynamically construct `tensor<...xf32>` constants using `tensor.from_elements`.
* **7 Demo Functions**:
  1. `build_add_relu_function` — Builds addition followed by activation.
  2. `build_sub_mul_function` — Constructs subtraction and multiplication on 1D tensors.
  3. `build_div_function` — Constructs element-wise division.
  4. `build_sigmoid_function` — Evaluates logistic activation.
  5. `build_transpose_function` — Validates transposition on a 2D tensor (`2x3` $\rightarrow$ `3x2`).
  6. `build_matmul_function` — Validates matrix multiplication (`2x3` $\times$ `3x2` $\rightarrow$ `2x2`).
  7. `build_full_pipeline_function` — Constructs a complete neural-network forward pass.

---

## 🧬 3. C Frontend Parser: `parse.py`

[parse.py](file:///c:/projects/MLIR%203/MLIR-DIALECT-FOR-TENSOR-OPERATION/parse.py) translates a restricted C subset into `tensor_ops` MLIR using regular expressions.

The translation workflow is:
1. **Preprocessing (`_strip_comments`)**: Removes standard single-line (`//`) and multi-line (`/* ... */`) comments.
2. **Function Extraction (`_extract_function`)**: Locates the function signature `float <name>() {` and extracts the statement block inside the outer braces `{}`.
3. **Statement Tokenization**: Standardizes each statement by removing whitespace and matching it against three compiled regex patterns:
   * `_CONST`: Matches constant declarations, e.g. `float x = 3.5;`.
   * `_BINOP`: Matches binary expressions, e.g. `float x = add(a, b);`. Supports `add`, `sub`, `mul`, and `div`.
   * `_UNOP`: Matches unary activation functions, e.g. `float y = relu(x);` or `float y = sigmoid(x);`.
   * `_RETURN`: Matches the exit statement `return x;`.
4. **Symbol Table Tracking**: A local dictionary maps C variable names to their generated xDSL `SSAValue` references. This guarantees that operands are looked up correctly, maintaining SSA def-before-use properties.

---

## 🔍 4. Semantic Verification & Shape Checking: `verifier.py`

[verifier.py](file:///c:/projects/MLIR%203/MLIR-DIALECT-FOR-TENSOR-OPERATION/verifier.py) performs semantic validation on the IR. It supplements xDSL's structural verification (`module.verify()`) with custom tensor dimension checks:

* **Binary Op Verification (`check_shape_mismatch`)**: Verifies that both operands have matching shapes. For example, adding `tensor<4xf32>` to `tensor<8xf32>` triggers a descriptive error:
  `[SHAPE MISMATCH] tensor<4xf32> vs tensor<8xf32>`.
* **Transpose Verification (`check_transpose_shape`)**: Verifies that transposing a 2D matrix of shape `MxN` results in a shape of exactly `NxM`.
* **Matmul Verification (`check_matmul_shape`)**: Verifies that the inner dimensions of the matrices match: LHS columns must equal RHS rows ($K = K$). It also ensures that the output tensor matches the outer dimensions ($M \times N$).

---

## 🔄 5. Optimization & Lowering Passes: `passes.py`

[passes.py](file:///c:/projects/MLIR%203/MLIR-DIALECT-FOR-TENSOR-OPERATION/passes.py) contains the core optimization passes, implemented as `RewritePattern` classes:

### Phase 3: Dead Code Elimination (DCE)
Uses xDSL's `DeadCodeElimination` pass to traverse the SSA graph and remove operations whose results are never consumed by any other operation.

### Phase 4: Constant Folding
Locates binary operators (`add`, `sub`, `mul`, `div`) where both operands are constants (i.e. defined by `arith.constant`). It evaluates the arithmetic at compile time and replaces the operation with a single `arith.constant` representing the result.
* **Pattern Classes**: `ConstantFoldAdd`, `ConstantFoldSub`, `ConstantFoldMul`, `ConstantFoldDiv`.
* **Guard Condition**: Ensures operands are scalar floats (`f32`) and not multidimensional tensors.

### Phase 5: Op Fusion
* **Fuser (`FuseAddRelu`)**: Identifies pattern sequences where a `tensor_ops.add` is followed by a `tensor_ops.relu`.
* **Single-Use Check**: Verifies that the intermediate result of the addition has exactly one use (the ReLU operation itself). If it is used by other operations, fusion is bypassed to maintain SSA validity.
* **Rewrite**: Replaces both operations with a single `tensor_ops.add_relu` fused operation.

### Phase 6: Lowering Pass
Replaces high-level `tensor_ops` operations with standard, lower-level MLIR representations:
* **Scalar Lowerings**: Maps arithmetic and activation ops to standard `arith` and `math` instructions (e.g. `relu` to `arith.maximumf`).
* **2D Shape Lowerings**: Replaces `tensor_ops.transpose` and `tensor_ops.matmul` with `linalg.transpose` and `linalg.matmul`. It generates a zero-initialized destination buffer (`tensor.from_elements` filled with `0.0`) to store the output.

---

## 🧬 6. LLVM Backend Dialect Lowering: `llvm_backend.py`

[llvm_backend.py](file:///c:/projects/MLIR%203/MLIR-DIALECT-FOR-TENSOR-OPERATION/llvm_backend.py) lowers the standard MLIR dialects (`arith`, `math`, `func`) to the `llvm` dialect in xDSL:

* **Operation Mapping**:
  * `arith.constant` lowers to `llvm.mlir.constant`.
  * `arith.addf`/`subf`/`mulf`/`divf`/`negf` lower to `llvm.fadd`/`fsub`/`fmul`/`fdiv`/`fneg`.
  * `func.func` and `func.return` lower to `llvm.func` and `llvm.return`.
* **Intrinsic Calls**: Translates non-linear and conditional math operations into target-independent LLVM intrinsics using `llvm.CallIntrinsicOp`:
  * `arith.maximumf` lowers to `@llvm.maxnum.f32`.
  * `math.exp` lowers to `@llvm.exp.f32`.

---

## 💻 7. Native Code Generation & Compilation: `codegen.py`

[codegen.py](file:///c:/projects/MLIR%203/MLIR-DIALECT-FOR-TENSOR-OPERATION/codegen.py) handles the back-end translation of standard MLIR ops into native assembly using `llvmlite` and invokes `clang` to produce the final executable:

* **Code Generator (`LLVMCodegen`)**: Translates MLIR operations into LLVM builder calls using `llvmlite.ir`:
  * `arith.constant` translates to `ir.Constant(ir.FloatType(), value)`.
  * `arith.addf`/`subf`/`mulf`/`divf`/`negf` map to `builder.fadd`, `builder.fsub`, `builder.fmul`, `builder.fdiv`, and `builder.fneg`.
  * Non-linear functions map to intrinsic declarations:
    * `arith.maximumf` translates to a call to the `@llvm.maxnum.f32` intrinsic.
    * `math.exp` translates to a call to the `@llvm.exp.f32` intrinsic.
* **Compilation Pipeline (`compile_and_run`)**:
  1. Writes the generated LLVM IR to a temporary file (`out.ll`).
  2. Generates a C main wrapper (`main.c`) that declares the compiled function and prints its return value:
     ```c
     #include <stdio.h>
     float forward();
     int main() {
         printf("%f\n", (double)forward());
         return 0;
     }
     ```
  3. Invokes `clang` via `subprocess.run` to compile both `out.ll` and `main.c` together into a single native binary.
  4. Executes the compiled binary and captures its stdout to retrieve the result of the computation.
