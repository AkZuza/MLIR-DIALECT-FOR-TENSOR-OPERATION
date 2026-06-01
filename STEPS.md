# 🚶 Tutorial: Running & Extending the MLIR Compiler

This step-by-step guide explains how to compile custom MLIR/C sources, run tests, and extend the compiler with new operations, lowerings, and optimizations.

---

## 🏗️ 1. Setup & Environment

The compiler requires **Python 3.11+** and the **Clang compiler** installed on your system.

### Virtual Environment Activation

Before running the compiler, activate the virtual environment:

```bash
# On Linux or macOS
source venv/bin/activate

# On Windows (Command Prompt)
venv\Scripts\activate.bat

# On Windows (PowerShell)
.\venv\Scripts\Activate.ps1
```

If dependencies are missing, install them:
```bash
pip install xdsl llvmlite
```

Verify that Clang is installed:
```bash
clang --version
```

---

## 🏃 2. Running the Compiler

### Run the MLIR Frontend Compiler
To compile the default [main.mlir](file:///c:/projects/MLIR%203/MLIR-DIALECT-FOR-TENSOR-OPERATION/main.mlir) file down to a native binary:

```bash
python main.py
```
This executes all 9 compiler phases, writes the native executable (`final.exe` on Windows, `final` on Linux) to the root directory, and runs it to print the output.

To compile a custom `.mlir` file:
```bash
python main.py tests/mlir/matmul.mlir
```

To run using the cross-platform wrapper script:
```bash
./run.sh
```

### Run the C Frontend Compiler
To parse a C source file, translate it into MLIR, and compile it:

```bash
python parse.py main.c
```

This compiles your C code (e.g., `main.c` containing the function `forward()`) and generates a dedicated native executable and compilation artifacts inside the `build/forward/` subdirectory.

To manually execute the compiled native binary at any time, run:
* **Windows (PowerShell or CMD)**:
  ```powershell
  .\build\forward\out.exe
  ```
* **Linux / macOS / WSL**:
  ```bash
  ./build/forward/out
  ```

---

## 🧪 3. Running Verification & Tests

To run all automated verification steps and test suites (~58 tests):

```bash
# Using the cross-platform verification script
./build.sh
```

Alternatively, run individual test suites:

```bash
# Run smoke tests
python -m unittest tests.py

# Run targeted optimization passes tests
python test_demo.py

# Run backend codegen and execution integration tests
python tests/test_llvm_codegen.py
```

---

## ✍️ 4. Editing Source Files

### Edit `main.mlir`
The default program in [main.mlir](file:///c:/projects/MLIR%203/MLIR-DIALECT-FOR-TENSOR-OPERATION/main.mlir) represents a single neural layer:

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

#### Rules for editing `.mlir` files:
1. **Single Function**: The module must contain exactly one function named `@forward` that returns a single `f32` value.
2. **Scalar Inputs**: Use scalar `f32` inputs for native execution. Multidimensional tensors are supported for IR-level verification and optimizations.
3. **Format**: Specify custom operations in quoted form: `"tensor_ops.op"(args) : (types) -> f32`.

### Example: Compile a Sigmoid Activation
Replace the function body in `main.mlir` with a sigmoid activation:

```mlir
func.func @forward() -> f32 {
  %x   = arith.constant 0.000000e+00 : f32
  %out = "tensor_ops.sigmoid"(%x) : (f32) -> f32
  func.return %out : f32
}
```
Run `python main.py` to compile and execute the code. The output will print `0.500000` (since $\text{sigmoid}(0) = 0.5$).

---

## 🛠️ 5. Extending the Compiler

This section explains how to extend the compiler with a new operation (e.g. absolute value: `abs`).

### Step A: Define the Operation in `dialect.py`
Add the operation definition as an `IRDLOperation` subclass in [dialect.py](file:///c:/projects/MLIR%203/MLIR-DIALECT-FOR-TENSOR-OPERATION/dialect.py):

```python
@irdl_op_definition
class TensorAbsOp(IRDLOperation):
    """
    Absolute Value activation: result = |inp|
    """
    name = "tensor_ops.abs"
    inp = operand_def()
    res = result_def()

    def __init__(self, inp: SSAValue):
        super().__init__(operands=[inp], result_types=[inp.type])
```

Register the new operation class in the `TensorOpsDialect` list at the bottom of the file:
```python
class TensorOpsDialect(Dialect):
    name = "tensor_ops"
    operations = [
        ...,
        TensorAbsOp,   # Register the new op here
    ]
```

### Step B: Define a Lowering Rewrite Pattern in `passes.py`
In [passes.py](file:///c:/projects/MLIR%203/MLIR-DIALECT-FOR-TENSOR-OPERATION/passes.py), create a rewrite pattern that lowers the high-level custom operation down to standard dialects.
We can lower `abs(x)` to $\max(x, -x)$ using standard `arith` operations:

```python
class LowerTensorAbs(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: TensorAbsOp, rewriter: PatternRewriter):
        neg = NegfOp(op.inp)
        abs_val = MaximumfOp(op.inp, neg.result)
        rewriter.insert_op(neg, InsertPoint.before(op))
        rewriter.replace_op(op, abs_val)
```

Add your rewrite pattern (`LowerTensorAbs()`) to the compilation pipeline in **Phase 6** of [main.py](file:///c:/projects/MLIR%203/MLIR-DIALECT-FOR-TENSOR-OPERATION/main.py):

```diff
     apply_passes(module, [
         LowerTensorAdd(), LowerTensorSub(), LowerTensorMul(), LowerTensorDiv(),
-        LowerTensorRelu(), LowerTensorSigmoid(), LowerTensorAddRelu(),
+        LowerTensorRelu(), LowerTensorSigmoid(), LowerTensorAddRelu(), LowerTensorAbs(),
     ], ctx)
```

Now, the compiler can parse `"tensor_ops.abs"` in `.mlir` files and lower it to standard MLIR!
