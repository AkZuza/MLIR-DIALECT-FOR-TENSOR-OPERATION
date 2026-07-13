"""
tests/test_llvm_codegen.py
--------------------------
End-to-end tests: tensor_ops source -> arith lowering -> LLVM IR -> executable.

Each test demonstrates the complete pipeline:
  1. Build source IR using the custom tensor_ops dialect
  2. Apply the lowering pass (tensor_ops -> arith/math)
  3. Run codegen to emit llvmlite LLVM IR
  4. Compile to a native object file and link an executable
  5. Run the executable and assert the computed float result

Run with:  python tests/test_llvm_codegen.py
"""

import sys
import io
import unittest

sys.path.insert(0, ".")

from xdsl.context import Context
from xdsl.printer import Printer
from xdsl.dialects.builtin import ModuleOp, f32, FloatAttr
from xdsl.dialects.arith import ConstantOp
from xdsl.dialects import func
from xdsl.ir import Block, Region
from xdsl.pattern_rewriter import GreedyRewritePatternApplier, PatternRewriteWalker
from xdsl.transforms.dead_code_elimination import DeadCodeElimination

from ir_builder import build_context, make_tensor_2d
from dialect import (
    TensorAddOp, TensorSubOp, TensorMulOp, TensorDivOp,
    TensorReluOp, TensorSigmoidOp, TensorMatmulOp,
)
from passes import (
    ConstantFoldAdd, ConstantFoldMul,
    LowerTensorAdd, LowerTensorSub, LowerTensorMul, LowerTensorDiv,
    LowerTensorRelu, LowerTensorSigmoid, LowerTensorAddRelu, LowerTensorMatmul,
)
from codegen import LLVMCodegen, compile_and_run, compile_and_run_tensor
from xdsl.dialects.builtin import TensorType

SEP  = "-" * 64
SEP2 = "=" * 64


# ── Utilities ─────────────────────────────────────────────────────────────────

def sprint(module: ModuleOp) -> str:
    buf = io.StringIO()
    Printer(stream=buf).print_op(module)
    return buf.getvalue()


def apply_passes(module: ModuleOp, patterns: list, ctx: Context):
    greedy = GreedyRewritePatternApplier(patterns, ctx=ctx)
    PatternRewriteWalker(greedy).rewrite_module(module)


LOWER_ALL = [
    LowerTensorAdd(), LowerTensorSub(), LowerTensorMul(), LowerTensorDiv(),
    LowerTensorRelu(), LowerTensorSigmoid(), LowerTensorAddRelu(),
]


def lower(module: ModuleOp, ctx: Context):
    apply_passes(module, LOWER_ALL, ctx)


def codegen_ir(module: ModuleOp) -> str:
    cg = LLVMCodegen()
    cg.codegen_module(module)
    return cg.get_ir()


# ═════════════════════════════════════════════════════════════════════════════
# 1. relu — source to executable
# ═════════════════════════════════════════════════════════════════════════════

class TestReluExecution(unittest.TestCase):
    """relu(a + b) compiled to native code and executed."""

    def _build_relu_add(self, av: float, bv: float) -> tuple[ModuleOp, Context]:
        ctx = build_context()
        a   = ConstantOp(FloatAttr(av, f32), f32)
        b   = ConstantOp(FloatAttr(bv, f32), f32)
        add = TensorAddOp(a.result, b.result)
        relu = TensorReluOp(add.results[0])
        ret  = func.ReturnOp(relu.results[0])
        block  = Block([a, b, add, relu, ret])
        module = ModuleOp([func.FuncOp("relu_fn", ([], [f32]), Region([block]))])
        return module, ctx

    def test_relu_positive_result(self):
        """relu(3.0 + 4.0) = 7.0  — positive: pass through unchanged."""
        module, ctx = self._build_relu_add(3.0, 4.0)
        source_ir = sprint(module)

        print(f"\n{'[test_relu_positive_result]':}")
        print(f"\n  Source IR (tensor_ops dialect):\n{SEP}")
        print(source_ir)

        lower(module, ctx)
        arith_ir = sprint(module)
        print(f"\n  After lowering (arith + math):\n{SEP}")
        print(arith_ir)

        llvm_ir = codegen_ir(module)
        print(f"\n  LLVM IR (.ll format):\n{SEP}")
        print(llvm_ir)

        result = compile_and_run(module, "relu_fn")
        print(f"\n  Executable output: relu(3.0 + 4.0) = {result}")

        self.assertIn("tensor_ops.add",  source_ir)
        self.assertIn("tensor_ops.relu", source_ir)
        self.assertIn("arith.addf",      arith_ir)
        self.assertIn("arith.maximumf",  arith_ir)
        self.assertIn("fadd",            llvm_ir)
        self.assertIn("llvm.maxnum.f32", llvm_ir)
        self.assertAlmostEqual(result, 7.0, places=4)
        print(f"\n[PASS] relu(3.0 + 4.0) = {result}")

    def test_relu_clips_negative_result(self):
        """relu(-3.0 + 1.0) = relu(-2.0) = 0.0  — negative: clipped to zero."""
        module, ctx = self._build_relu_add(-3.0, 1.0)
        source_ir = sprint(module)

        print(f"\n  Source IR (tensor_ops dialect):\n{SEP}")
        print(source_ir)

        lower(module, ctx)
        arith_ir = sprint(module)
        llvm_ir  = codegen_ir(module)

        print(f"\n  LLVM IR:\n{SEP}")
        print(llvm_ir)

        result = compile_and_run(module, "relu_fn")
        print(f"\n  Executable output: relu(-3.0 + 1.0) = {result}")

        self.assertAlmostEqual(result, 0.0, places=4)
        print(f"\n[PASS] relu(-3.0 + 1.0) = {result}  (negative clipped to 0)")

    def test_relu_zero_input(self):
        """relu(0.0 + 0.0) = 0.0  — boundary: relu(0) = 0."""
        module, ctx = self._build_relu_add(0.0, 0.0)
        lower(module, ctx)
        result = compile_and_run(module, "relu_fn")
        self.assertAlmostEqual(result, 0.0, places=4)
        print(f"\n[PASS] relu(0.0 + 0.0) = {result}")


# ═════════════════════════════════════════════════════════════════════════════
# 2. sigmoid — source to executable
# ═════════════════════════════════════════════════════════════════════════════

class TestSigmoidExecution(unittest.TestCase):
    """sigmoid(x) compiled to native code and executed."""

    def _build_sigmoid(self, xv: float) -> tuple[ModuleOp, Context]:
        ctx = build_context()
        x   = ConstantOp(FloatAttr(xv, f32), f32)
        sig = TensorSigmoidOp(x.result)
        ret = func.ReturnOp(sig.results[0])
        block  = Block([x, sig, ret])
        module = ModuleOp([func.FuncOp("sigmoid_fn", ([], [f32]), Region([block]))])
        return module, ctx

    def test_sigmoid_at_zero_equals_half(self):
        """sigmoid(0.0) = 0.5  — mathematical identity."""
        module, ctx = self._build_sigmoid(0.0)
        source_ir = sprint(module)

        print(f"\n  Source IR (tensor_ops dialect):\n{SEP}")
        print(source_ir)

        lower(module, ctx)
        arith_ir = sprint(module)
        print(f"\n  After lowering (arith + math):\n{SEP}")
        print(arith_ir)

        llvm_ir = codegen_ir(module)
        print(f"\n  LLVM IR (.ll format):\n{SEP}")
        print(llvm_ir)

        result = compile_and_run(module, "sigmoid_fn")
        print(f"\n  Executable output: sigmoid(0.0) = {result}")

        self.assertIn("tensor_ops.sigmoid", source_ir)
        self.assertIn("math.exp",    arith_ir)
        self.assertIn("arith.divf",  arith_ir)
        self.assertIn("llvm.exp.f32", llvm_ir)
        self.assertIn("fdiv",         llvm_ir)
        self.assertAlmostEqual(result, 0.5, places=4)
        print(f"\n[PASS] sigmoid(0.0) = {result}")

    def test_sigmoid_large_positive_approaches_one(self):
        """sigmoid(10.0) ~ 1.0  — large positive saturates to 1."""
        module, ctx = self._build_sigmoid(10.0)
        lower(module, ctx)
        result = compile_and_run(module, "sigmoid_fn")
        self.assertGreater(result, 0.99)
        print(f"\n[PASS] sigmoid(10.0) = {result:.6f} (expected ~1.0)")

    def test_sigmoid_large_negative_approaches_zero(self):
        """sigmoid(-10.0) ~ 0.0  — large negative saturates to 0."""
        module, ctx = self._build_sigmoid(-10.0)
        lower(module, ctx)
        result = compile_and_run(module, "sigmoid_fn")
        self.assertLess(result, 0.01)
        print(f"\n[PASS] sigmoid(-10.0) = {result:.6f} (expected ~0.0)")

    def test_sigmoid_symmetry(self):
        """sigmoid(-x) = 1 - sigmoid(x)  for any x."""
        module_pos, ctx_pos = self._build_sigmoid(1.5)
        lower(module_pos, ctx_pos)
        r_pos = compile_and_run(module_pos, "sigmoid_fn")

        module_neg, ctx_neg = self._build_sigmoid(-1.5)
        lower(module_neg, ctx_neg)
        r_neg = compile_and_run(module_neg, "sigmoid_fn")

        self.assertAlmostEqual(r_pos + r_neg, 1.0, places=4)
        print(f"\n[PASS] sigmoid(1.5) + sigmoid(-1.5) = {r_pos:.6f} + {r_neg:.6f} = {r_pos + r_neg:.6f}")


# ═════════════════════════════════════════════════════════════════════════════
# 3. ML scalar pipeline — source to executable
# ═════════════════════════════════════════════════════════════════════════════

class TestMLPipelineExecution(unittest.TestCase):
    """relu(inp * weight) + bias  — scalar ML forward step."""

    def _build_ml_step(self, inp: float, weight: float, bias: float) -> tuple[ModuleOp, Context]:
        ctx  = build_context()
        c_inp    = ConstantOp(FloatAttr(inp,    f32), f32)
        c_weight = ConstantOp(FloatAttr(weight, f32), f32)
        c_bias   = ConstantOp(FloatAttr(bias,   f32), f32)
        mul  = TensorMulOp(c_inp.result, c_weight.result)
        relu = TensorReluOp(mul.results[0])
        add  = TensorAddOp(relu.results[0], c_bias.result)
        ret  = func.ReturnOp(add.results[0])
        block  = Block([c_inp, c_weight, c_bias, mul, relu, add, ret])
        module = ModuleOp([func.FuncOp("ml_step", ([], [f32]), Region([block]))])
        return module, ctx

    def test_ml_step_positive_activation(self):
        """relu(2.0 * 1.0) + 0.5 = 2.5  — active neuron."""
        module, ctx = self._build_ml_step(inp=2.0, weight=1.0, bias=0.5)
        source_ir = sprint(module)

        print(f"\n  Source IR (tensor_ops dialect):\n{SEP}")
        print(source_ir)

        lower(module, ctx)
        arith_ir = sprint(module)
        print(f"\n  After lowering (arith):\n{SEP}")
        print(arith_ir)

        llvm_ir = codegen_ir(module)
        print(f"\n  LLVM IR:\n{SEP}")
        print(llvm_ir)

        result = compile_and_run(module, "ml_step")
        print(f"\n  Executable output: relu(2.0 * 1.0) + 0.5 = {result}")

        self.assertIn("tensor_ops.mul",  source_ir)
        self.assertIn("tensor_ops.relu", source_ir)
        self.assertIn("tensor_ops.add",  source_ir)
        self.assertIn("fmul",            llvm_ir)
        self.assertIn("llvm.maxnum.f32", llvm_ir)
        self.assertIn("fadd",            llvm_ir)
        self.assertAlmostEqual(result, 2.5, places=4)
        print(f"\n[PASS] relu(2.0 * 1.0) + 0.5 = {result}")

    def test_ml_step_dead_neuron(self):
        """relu(-2.0 * 3.0) + 0.5 = 0.5  — dead neuron (relu clips mul to 0)."""
        module, ctx = self._build_ml_step(inp=-2.0, weight=3.0, bias=0.5)
        lower(module, ctx)
        result = compile_and_run(module, "ml_step")
        self.assertAlmostEqual(result, 0.5, places=4)
        print(f"\n[PASS] relu(-2.0 * 3.0) + 0.5 = {result}  (dead neuron)")

    def test_ml_step_zero_bias(self):
        """relu(4.0 * 2.0) + 0.0 = 8.0  — no bias."""
        module, ctx = self._build_ml_step(inp=4.0, weight=2.0, bias=0.0)
        lower(module, ctx)
        result = compile_and_run(module, "ml_step")
        self.assertAlmostEqual(result, 8.0, places=4)
        print(f"\n[PASS] relu(4.0 * 2.0) + 0.0 = {result}")


# ═════════════════════════════════════════════════════════════════════════════
# 4. Arithmetic ops — source to executable
# ═════════════════════════════════════════════════════════════════════════════

class TestArithOpsExecution(unittest.TestCase):
    """Verify each scalar binary op compiles and produces the correct result."""

    def _build_op_fn(self, av: float, bv: float, op_cls, fn_name: str) -> tuple[ModuleOp, Context]:
        ctx = build_context()
        a   = ConstantOp(FloatAttr(av, f32), f32)
        b   = ConstantOp(FloatAttr(bv, f32), f32)
        op  = op_cls(a.result, b.result)
        ret = func.ReturnOp(op.results[0])
        block  = Block([a, b, op, ret])
        module = ModuleOp([func.FuncOp(fn_name, ([], [f32]), Region([block]))])
        return module, ctx

    def test_add_compiles_and_runs(self):
        """tensor_ops.add(10.0, 5.0) -> executable -> 15.0"""
        module, ctx = self._build_op_fn(10.0, 5.0, TensorAddOp, "add_fn")
        lower(module, ctx)
        result = compile_and_run(module, "add_fn")
        self.assertAlmostEqual(result, 15.0, places=4)
        print(f"\n[PASS] add(10.0, 5.0) = {result}")

    def test_sub_compiles_and_runs(self):
        """tensor_ops.sub(10.0, 3.0) -> executable -> 7.0"""
        module, ctx = self._build_op_fn(10.0, 3.0, TensorSubOp, "sub_fn")
        lower(module, ctx)
        result = compile_and_run(module, "sub_fn")
        self.assertAlmostEqual(result, 7.0, places=4)
        print(f"\n[PASS] sub(10.0, 3.0) = {result}")

    def test_mul_compiles_and_runs(self):
        """tensor_ops.mul(3.0, 4.0) -> executable -> 12.0"""
        module, ctx = self._build_op_fn(3.0, 4.0, TensorMulOp, "mul_fn")
        lower(module, ctx)
        result = compile_and_run(module, "mul_fn")
        self.assertAlmostEqual(result, 12.0, places=4)
        print(f"\n[PASS] mul(3.0, 4.0) = {result}")

    def test_div_compiles_and_runs(self):
        """tensor_ops.div(9.0, 3.0) -> executable -> 3.0"""
        module, ctx = self._build_op_fn(9.0, 3.0, TensorDivOp, "div_fn")
        lower(module, ctx)
        result = compile_and_run(module, "div_fn")
        self.assertAlmostEqual(result, 3.0, places=4)
        print(f"\n[PASS] div(9.0, 3.0) = {result}")


# ═════════════════════════════════════════════════════════════════════════════
# 5. Optimizations before codegen — DCE + constant folding + executable
# ═════════════════════════════════════════════════════════════════════════════

class TestOptimizedCodegen(unittest.TestCase):
    """Run DCE and constant folding before codegen; verify the executable result."""

    def test_dce_then_codegen(self):
        """Dead constant 99.0 is removed by DCE before LLVM codegen."""
        ctx  = build_context()
        a    = ConstantOp(FloatAttr(3.0,  f32), f32)
        b    = ConstantOp(FloatAttr(4.0,  f32), f32)
        dead = ConstantOp(FloatAttr(99.0, f32), f32)
        add  = TensorAddOp(a.result, b.result)
        relu = TensorReluOp(add.results[0])
        ret  = func.ReturnOp(relu.results[0])
        block  = Block([a, b, dead, add, relu, ret])
        module = ModuleOp([func.FuncOp("dce_fn", ([], [f32]), Region([block]))])

        source_ir = sprint(module)
        self.assertIn("9.900000e+01", source_ir)

        # Pass 1: DCE removes dead 99.0
        DeadCodeElimination().apply(ctx, module)
        # Pass 2: Lowering
        lower(module, ctx)

        arith_ir = sprint(module)
        self.assertNotIn("9.900000e+01", arith_ir)

        llvm_ir = codegen_ir(module)
        self.assertNotIn("99", llvm_ir)

        result = compile_and_run(module, "dce_fn")
        self.assertAlmostEqual(result, 7.0, places=4)
        print(f"\n[PASS] DCE + codegen: dead 99.0 removed, relu(3+4) = {result}")

    def test_constant_folding_then_codegen(self):
        """Constant fold add(3.0, 4.0) -> 7.0 before LLVM codegen."""
        ctx = build_context()
        a   = ConstantOp(FloatAttr(3.0, f32), f32)
        b   = ConstantOp(FloatAttr(4.0, f32), f32)
        add = TensorAddOp(a.result, b.result)
        ret = func.ReturnOp(add.results[0])
        block  = Block([a, b, add, ret])
        module = ModuleOp([func.FuncOp("fold_fn", ([], [f32]), Region([block]))])

        source_ir = sprint(module)
        self.assertIn("tensor_ops.add", source_ir)

        # Fold add(3.0, 4.0) -> arith.constant 7.0
        apply_passes(module, [ConstantFoldAdd()], ctx)
        DeadCodeElimination().apply(ctx, module)

        folded_ir = sprint(module)
        self.assertNotIn("tensor_ops.add", folded_ir)
        self.assertIn("7.000000e+00", folded_ir)

        llvm_ir = codegen_ir(module)
        print(f"\n  LLVM IR after folding:\n{SEP}")
        print(llvm_ir)

        result = compile_and_run(module, "fold_fn")
        self.assertAlmostEqual(result, 7.0, places=4)
        print(f"\n[PASS] Constant fold + codegen: add(3,4) folded to constant, result = {result}")

    def test_full_optimization_pipeline_before_codegen(self):
        """DCE -> fold -> fuse -> lower -> codegen -> run."""
        ctx  = build_context()
        a    = ConstantOp(FloatAttr(2.0, f32), f32)
        b    = ConstantOp(FloatAttr(3.0, f32), f32)
        dead = ConstantOp(FloatAttr(99.0, f32), f32)
        add  = TensorAddOp(a.result, b.result)
        relu = TensorReluOp(add.results[0])
        ret  = func.ReturnOp(relu.results[0])
        block  = Block([a, b, dead, add, relu, ret])
        module = ModuleOp([func.FuncOp("full_opt", ([], [f32]), Region([block]))])

        source_ir = sprint(module)
        print(f"\n  Source IR:\n{SEP}\n{source_ir}")

        # DCE
        DeadCodeElimination().apply(ctx, module)
        # Constant fold: add(2.0, 3.0) -> constant 5.0
        apply_passes(module, [ConstantFoldAdd()], ctx)
        DeadCodeElimination().apply(ctx, module)
        # Lower remaining tensor_ops (relu still needs lowering)
        lower(module, ctx)

        final_ir = sprint(module)
        print(f"\n  After all passes:\n{SEP}\n{final_ir}")

        llvm_ir = codegen_ir(module)
        print(f"\n  LLVM IR:\n{SEP}\n{llvm_ir}")

        result = compile_and_run(module, "full_opt")
        self.assertAlmostEqual(result, 5.0, places=4)
        print(f"\n[PASS] Full pipeline: DCE+fold+lower+codegen, relu(2+3) = {result}")


# ═════════════════════════════════════════════════════════════════════════════
# 6. LLVM IR content checks
# ═════════════════════════════════════════════════════════════════════════════

class TestLLVMIRContent(unittest.TestCase):
    """Verify the generated LLVM IR contains the expected instructions."""

    def _lower_and_ir(self, module: ModuleOp, ctx: Context) -> str:
        lower(module, ctx)
        return codegen_ir(module)

    def test_relu_ir_uses_maxnum_intrinsic(self):
        ctx = build_context()
        a   = ConstantOp(FloatAttr(1.0, f32), f32)
        relu = TensorReluOp(a.result)
        ret  = func.ReturnOp(relu.results[0])
        module = ModuleOp([func.FuncOp("f", ([], [f32]), Region([Block([a, relu, ret])]))])
        llvm_ir = self._lower_and_ir(module, ctx)
        self.assertIn("llvm.maxnum.f32", llvm_ir)
        self.assertNotIn("tensor_ops.", llvm_ir)   # dialect ops must be gone
        print(f"\n[PASS] relu LLVM IR contains llvm.maxnum.f32 intrinsic")

    def test_sigmoid_ir_uses_exp_intrinsic(self):
        ctx = build_context()
        x   = ConstantOp(FloatAttr(1.0, f32), f32)
        sig = TensorSigmoidOp(x.result)
        ret = func.ReturnOp(sig.results[0])
        module = ModuleOp([func.FuncOp("f", ([], [f32]), Region([Block([x, sig, ret])]))])
        llvm_ir = self._lower_and_ir(module, ctx)
        self.assertIn("llvm.exp.f32",  llvm_ir)
        self.assertIn("fdiv",          llvm_ir)
        self.assertNotIn("tensor_ops.", llvm_ir)
        print(f"\n[PASS] sigmoid LLVM IR contains llvm.exp.f32 + fdiv")

    def test_mul_ir_uses_fmul(self):
        ctx = build_context()
        a   = ConstantOp(FloatAttr(3.0, f32), f32)
        b   = ConstantOp(FloatAttr(4.0, f32), f32)
        mul = TensorMulOp(a.result, b.result)
        ret = func.ReturnOp(mul.results[0])
        module = ModuleOp([func.FuncOp("f", ([], [f32]), Region([Block([a, b, mul, ret])]))])
        llvm_ir = self._lower_and_ir(module, ctx)
        self.assertIn("fmul",           llvm_ir)
        self.assertNotIn("tensor_ops.", llvm_ir)
        print(f"\n[PASS] mul LLVM IR uses fmul instruction")

    def test_sub_ir_uses_fsub(self):
        ctx = build_context()
        a   = ConstantOp(FloatAttr(5.0, f32), f32)
        b   = ConstantOp(FloatAttr(2.0, f32), f32)
        sub = TensorSubOp(a.result, b.result)
        ret = func.ReturnOp(sub.results[0])
        module = ModuleOp([func.FuncOp("f", ([], [f32]), Region([Block([a, b, sub, ret])]))])
        llvm_ir = self._lower_and_ir(module, ctx)
        self.assertIn("fsub",           llvm_ir)
        self.assertNotIn("tensor_ops.", llvm_ir)
        print(f"\n[PASS] sub LLVM IR uses fsub instruction")

    def test_function_defined_in_llvm_ir(self):
        """Each compiled function must appear as 'define float @fn_name()'."""
        ctx = build_context()
        x   = ConstantOp(FloatAttr(2.0, f32), f32)
        relu = TensorReluOp(x.result)
        ret  = func.ReturnOp(relu.results[0])
        module = ModuleOp([func.FuncOp("my_relu", ([], [f32]), Region([Block([x, relu, ret])]))])
        llvm_ir = self._lower_and_ir(module, ctx)
        self.assertIn('define float @"my_relu"', llvm_ir)
        print(f"\n[PASS] LLVM IR defines function @my_relu")


# ═════════════════════════════════════════════════════════════════════════════
# 7. matmul — source to executable (tensor<...xf32> result, via out-pointer)
# ═════════════════════════════════════════════════════════════════════════════

class TestMatmulExecution(unittest.TestCase):
    """tensor_ops.matmul -> linalg.matmul compiled to native code and executed."""

    def _build_matmul(self) -> tuple[ModuleOp, Context, list[int]]:
        # A (2x3) @ B (3x2) -> (2x2), matching tests/mlir/matmul.mlir
        ctx = build_context()
        ops_a, a = make_tensor_2d([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3)
        ops_b, b = make_tensor_2d([7.0, 8.0, 9.0, 10.0, 11.0, 12.0], 3, 2)
        out_shape = [2, 2]
        mm  = TensorMatmulOp(a, b, TensorType(f32, out_shape))
        ret = func.ReturnOp(mm.results[0])
        block  = Block(ops_a + ops_b + [mm, ret])
        module = ModuleOp([func.FuncOp("matmul_fn", ([], [TensorType(f32, out_shape)]), Region([block]))])
        return module, ctx, out_shape

    def test_matmul_compiles_and_runs(self):
        """A(2x3) @ B(3x2) -> [[58, 64], [139, 154]]"""
        module, ctx, shape = self._build_matmul()
        source_ir = sprint(module)

        apply_passes(module, [LowerTensorMatmul()], ctx)
        lowered_ir = sprint(module)
        print(f"\n  After lowering (linalg.matmul):\n{SEP}")
        print(lowered_ir)

        llvm_ir = codegen_ir(module)
        print(f"\n  LLVM IR:\n{SEP}")
        print(llvm_ir)

        result = compile_and_run_tensor(module, "matmul_fn", shape)
        print(f"\n  Executable output: A @ B = {result}")

        self.assertIn("tensor_ops.matmul", source_ir)
        self.assertIn("linalg.matmul", lowered_ir)
        self.assertNotIn("tensor_ops.", lowered_ir)
        self.assertIn("fmul", llvm_ir)
        self.assertIn("getelementptr", llvm_ir)
        self.assertEqual(len(result), 4)
        for expected, actual in zip([58.0, 64.0, 139.0, 154.0], result):
            self.assertAlmostEqual(expected, actual, places=4)
        print(f"\n[PASS] matmul: A(2x3) @ B(3x2) = {result}")


if __name__ == "__main__":
    print(SEP2)
    print("  LLVM Codegen Tests — tensor_ops -> arith -> LLVM IR -> executable")
    print(SEP2)
    loader = unittest.TestLoader()
    suite  = loader.loadTestsFromModule(sys.modules[__name__])
    runner = unittest.TextTestRunner(verbosity=2, stream=sys.stdout)
    runner.run(suite)
