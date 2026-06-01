# Presentation Guide — MLIR Dialect for Tensor Operations

## What to say at the start (30 seconds)

> "This project builds a custom MLIR-style compiler dialect called `tensor_ops`
> using the `xdsl` Python framework. A dialect is how MLIR organises operations —
> think of it as a mini language for a specific domain. Ours targets tensor
> computations like the ones used in machine learning."

---

## Demo order (run each script from the project root)

### Step 1 — Show the dialect definition

> "First, let me show what the dialect actually looks like."

Open `dialect.py` and point to one op — `TensorAddOp` is the simplest:

```python
@irdl_op_definition
class TensorAddOp(IRDLOperation):
    name = "tensor_ops.add"
    lhs = operand_def()
    rhs = operand_def()
    res = result_def()
    def __init__(self, lhs, rhs):
        super().__init__(operands=[lhs, rhs], result_types=[lhs.type])
```

> "Each operation declares its operands and result using `xdsl.irdl`. The framework
> handles SSA value tracking, type propagation, and verification for us.
> We have 9 operations across 4 categories."

Run:
```bash
python example/01_dialect.py
```

---

### Step 2 — Show IR generation

> "Next I'll show how we build real MLIR-style IR from those ops."

Run:
```bash
python example/02_ir_build.py
```

> "You can see the IR uses SSA form — every value is defined once and referred to
> by name. The `tensor.from_elements` builds a tensor from scalar constants.
> Our custom ops appear as `tensor_ops.add`, `tensor_ops.matmul`, etc."

Point out:
- `tensor<4xf32>` — 1D tensor
- `tensor<2x3xf32>` — 2D tensor (transpose / matmul inputs)
- The full ML pipeline at the bottom: `mul → relu → add`

---

### Step 3 — Shape safety / verification

> "The verifier checks that operand shapes are compatible at compile time —
> before any code runs."

Run:
```bash
python example/03_verify.py
```

> "Here you can see that adding `tensor<4xf32>` to `tensor<8xf32>` is caught
> immediately, and so is a matmul with mismatched inner dimensions."

---

### Step 4 — Optimization passes

> "Now the interesting part — compiler passes that transform the IR."

Run:
```bash
python example/04_passes.py
```

Walk through each section:

| Pass | What to say |
|---|---|
| **DCE** | "The constant `99.0` is defined but never used. Dead code elimination removes it automatically." |
| **Constant Folding** | "`add(3.0, 4.0)` — both inputs are known at compile time, so the op is replaced with its answer: `7.0`. The op disappears entirely." |
| **Op Fusion** | "`add` followed immediately by `relu`, with the add result used only once — we merge them into a single fused op `add_relu`. Fewer ops means faster execution." |

---

### Step 5 — Lowering

> "Finally, lowering converts our high-level dialect down to standard MLIR
> operations that a backend can actually compile."

Run:
```bash
python example/05_lower.py
```

> "Before: `tensor_ops.add`, `tensor_ops.relu`, `tensor_ops.matmul`.
> After: `arith.addf`, `arith.maximumf`, `linalg.matmul`.
> Our dialect has been completely erased — every op is now a standard MLIR op."

---

## Full pipeline in one command

```bash
python main.py
```

> "This runs all seven phases in sequence — dialect registration, IR generation,
> verification, DCE, constant folding, op fusion, and lowering."

---

## Key points to emphasise

1. **MLIR concepts used correctly** — SSA form, regions, blocks, dialects, passes, lowering.
2. **Real framework** — `xdsl` is a genuine Python MLIR implementation, not a toy.
3. **Four passes** — each is a separate, composable transformation.
4. **Lowering chain** — `tensor_ops → arith + math + linalg`, mirroring how real compilers work.

---

## If asked "why xdsl and not MLIR C++?"

> "xdsl is a full Python implementation of the MLIR infrastructure. It lets us
> demonstrate the same concepts — dialects, SSA IR, pattern rewriting, lowering —
> without needing a multi-gigabyte LLVM build. The dialect design would be
> identical in C++ MLIR."

---

## Files to have open

| File | Purpose |
|---|---|
| `dialect.py` | Dialect + op definitions |
| `passes.py` | All four passes |
| `example/04_passes.py` | Live demo of passes |
| `example/05_lower.py` | Live demo of lowering |
