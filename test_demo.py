"""
test_demo.py
------------
Targeted demonstration tests for the tensor_ops dialect.
Each test focuses on one specific feature and prints before/after IR.

Run with:  python test_demo.py
"""

import sys
import io
import unittest

from xdsl.context import Context
from xdsl.printer import Printer
from xdsl.dialects.builtin import ModuleOp, f32, FloatAttr, TensorType
from xdsl.dialects.arith import ConstantOp, AddfOp
from xdsl.dialects import func
from xdsl.ir import Block, Region
from xdsl.pattern_rewriter import (
    PatternRewriter, GreedyRewritePatternApplier, PatternRewriteWalker
)
from xdsl.transforms.dead_code_elimination import DeadCodeElimination

from dialect import (
    TensorOpsDialect,
    TensorAddOp, TensorSubOp, TensorMulOp, TensorDivOp,
    TensorReluOp, TensorSigmoidOp,
    TensorTransposeOp, TensorMatmulOp, TensorAddReluOp,
)
from ir_builder import build_context, make_tensor_1d, make_tensor_2d
from passes import (
    ConstantFoldAdd, ConstantFoldSub, ConstantFoldMul, ConstantFoldDiv,
    FuseAddRelu,
    LowerTensorAdd, LowerTensorSub, LowerTensorMul, LowerTensorDiv,
    LowerTensorRelu, LowerTensorSigmoid, LowerTensorTranspose,
    LowerTensorMatmul, LowerTensorAddRelu,
)
from verifier import check_shape_mismatch, check_transpose_shape, check_matmul_shape


SEP = "-" * 60


def sprint(module: ModuleOp) -> str:
    buf = io.StringIO()
    Printer(stream=buf).print_op(module)
    return buf.getvalue()


def make_module(fn: func.FuncOp) -> ModuleOp:
    return ModuleOp([fn])


def scalar_fn(ops: list, ret_val, ret_type=None) -> func.FuncOp:
    ty = ret_type or f32
    ret = func.ReturnOp(ret_val)
    block = Block(ops + [ret])
    return func.FuncOp("demo", ([], [ty]), Region([block]))


def tensor_fn(ops: list, ret_val, ret_type) -> func.FuncOp:
    ret = func.ReturnOp(ret_val)
    block = Block(ops + [ret])
    return func.FuncOp("demo", ([], [ret_type]), Region([block]))


# ── Helpers ───────────────────────────────────────────────────────────────────

def apply_passes(module: ModuleOp, patterns: list, ctx: Context):
    greedy = GreedyRewritePatternApplier(patterns, ctx=ctx)
    PatternRewriteWalker(greedy).rewrite_module(module)


# ═════════════════════════════════════════════════════════════════════════════
# 1. Dialect Registration
# ═════════════════════════════════════════════════════════════════════════════

class TestDialectRegistration(unittest.TestCase):
    def test_all_9_ops_registered(self):
        """tensor_ops dialect must expose all 9 operations."""
        dialect = TensorOpsDialect()
        op_names = {op.name for op in dialect.operations}
        expected = {
            "tensor_ops.add", "tensor_ops.sub", "tensor_ops.mul", "tensor_ops.div",
            "tensor_ops.relu", "tensor_ops.sigmoid",
            "tensor_ops.transpose", "tensor_ops.matmul",
            "tensor_ops.add_relu",
        }
        missing = expected - op_names
        self.assertFalse(missing, f"Missing ops: {missing}")
        print(f"\n[PASS] All 9 ops registered: {sorted(op_names)}")

    def test_dialect_name(self):
        self.assertEqual(TensorOpsDialect.name, "tensor_ops")
        print("\n[PASS] Dialect name = 'tensor_ops'")


# ═════════════════════════════════════════════════════════════════════════════
# 2. IR Generation — one test per op category
# ═════════════════════════════════════════════════════════════════════════════

class TestIRGeneration(unittest.TestCase):
    def setUp(self):
        self.ctx = build_context()

    def test_binary_ops_1d_tensor(self):
        """Build and verify IR for add/sub/mul/div on tensor<4xf32>."""
        t = TensorType(f32, [4])
        ops_a, a = make_tensor_1d([1.0, 2.0, 3.0, 4.0])
        ops_b, b = make_tensor_1d([10.0, 20.0, 30.0, 40.0])

        add = TensorAddOp(a, b)
        sub = TensorSubOp(a, b)
        mul = TensorMulOp(a, b)
        div = TensorDivOp(a, b)
        ret = func.ReturnOp(add.results[0])

        block  = Block(ops_a + ops_b + [add, sub, mul, div, ret])
        module = ModuleOp([func.FuncOp("binary_ops", ([], [t]), Region([block]))])

        module.verify()
        ir = sprint(module)

        self.assertIn("tensor_ops.add", ir)
        self.assertIn("tensor_ops.sub", ir)
        self.assertIn("tensor_ops.mul", ir)
        self.assertIn("tensor_ops.div", ir)
        self.assertIn("tensor<4xf32>", ir)

        print(f"\n[PASS] Binary ops IR verified\n{SEP}\n{ir}")

    def test_unary_activation_ops(self):
        """Build and verify IR for relu and sigmoid on tensor<4xf32>."""
        t = TensorType(f32, [4])
        ops_a, a = make_tensor_1d([0.0, 1.0, -1.0, 2.0])

        relu    = TensorReluOp(a)
        sigmoid = TensorSigmoidOp(a)
        ret     = func.ReturnOp(relu.results[0])

        block  = Block(ops_a + [relu, sigmoid, ret])
        module = ModuleOp([func.FuncOp("activation_ops", ([], [t]), Region([block]))])

        module.verify()
        ir = sprint(module)

        self.assertIn("tensor_ops.relu", ir)
        self.assertIn("tensor_ops.sigmoid", ir)
        print(f"\n[PASS] Unary activation ops IR verified\n{SEP}\n{ir}")

    def test_transpose_op_2d(self):
        """Build tensor<2x3xf32> transpose -> tensor<3x2xf32>."""
        t_in  = TensorType(f32, [2, 3])
        t_out = TensorType(f32, [3, 2])
        ops_a, a = make_tensor_2d([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3)

        tr  = TensorTransposeOp(a, t_out)
        ret = func.ReturnOp(tr.results[0])

        block  = Block(ops_a + [tr, ret])
        module = ModuleOp([func.FuncOp("transpose_op", ([], [t_out]), Region([block]))])

        module.verify()
        ir = sprint(module)

        self.assertIn("tensor_ops.transpose", ir)
        self.assertIn("tensor<2x3xf32>", ir)
        self.assertIn("tensor<3x2xf32>", ir)
        print(f"\n[PASS] Transpose op IR verified\n{SEP}\n{ir}")

    def test_matmul_op_2d(self):
        """Build (2x3) @ (3x2) -> (2x2) matmul IR."""
        t_out = TensorType(f32, [2, 2])
        ops_a, a = make_tensor_2d([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3)
        ops_b, b = make_tensor_2d([7.0, 8.0, 9.0, 10.0, 11.0, 12.0], 3, 2)

        mm  = TensorMatmulOp(a, b, t_out)
        ret = func.ReturnOp(mm.results[0])

        block  = Block(ops_a + ops_b + [mm, ret])
        module = ModuleOp([func.FuncOp("matmul_op", ([], [t_out]), Region([block]))])

        module.verify()
        ir = sprint(module)

        self.assertIn("tensor_ops.matmul", ir)
        self.assertIn("tensor<2x3xf32>", ir)
        self.assertIn("tensor<3x2xf32>", ir)
        self.assertIn("tensor<2x2xf32>", ir)
        print(f"\n[PASS] Matmul op IR verified\n{SEP}\n{ir}")

    def test_ml_forward_pass_pipeline(self):
        """Simulate mul(input,weight) -> relu -> add(bias)."""
        t = TensorType(f32, [4])
        ops_inp,    inp    = make_tensor_1d([2.0, -1.0,  3.0, -2.0])
        ops_weight, weight = make_tensor_1d([1.0,  1.0,  1.0,  1.0])
        ops_bias,   bias   = make_tensor_1d([0.5,  0.5,  0.5,  0.5])

        mul  = TensorMulOp(inp, weight)
        relu = TensorReluOp(mul.results[0])
        add  = TensorAddOp(relu.results[0], bias)
        ret  = func.ReturnOp(add.results[0])

        block  = Block(ops_inp + ops_weight + ops_bias + [mul, relu, add, ret])
        module = ModuleOp([func.FuncOp("forward_pass", ([], [t]), Region([block]))])

        module.verify()
        ir = sprint(module)

        self.assertIn("tensor_ops.mul", ir)
        self.assertIn("tensor_ops.relu", ir)
        self.assertIn("tensor_ops.add", ir)
        print(f"\n[PASS] ML forward pass IR verified\n{SEP}\n{ir}")


# ═════════════════════════════════════════════════════════════════════════════
# 3. Shape Safety / Verifier
# ═════════════════════════════════════════════════════════════════════════════

class TestShapeSafety(unittest.TestCase):
    def setUp(self):
        self.ctx = build_context()

    def test_matching_shapes_valid(self):
        _, a = make_tensor_1d([1.0, 2.0, 3.0, 4.0])
        _, b = make_tensor_1d([5.0, 6.0, 7.0, 8.0])
        result = check_shape_mismatch("add", a, b)
        self.assertEqual(result, "VALID")
        print(f"\n[PASS] tensor<4xf32> + tensor<4xf32> -> {result}")

    def test_mismatched_1d_shapes_detected(self):
        from xdsl.dialects.tensor import FromElementsOp
        _, a = make_tensor_1d([1.0, 2.0, 3.0, 4.0])
        t8 = TensorType(f32, [8])
        c8 = [ConstantOp(FloatAttr(1.0, f32), f32) for _ in range(8)]
        b8 = FromElementsOp(*[c.result for c in c8], result_type=t8)
        result = check_shape_mismatch("add", a, b8.result)
        self.assertIn("MISMATCH", result)
        print(f"\n[PASS] tensor<4xf32> + tensor<8xf32> -> {result}")

    def test_mismatched_2d_shapes_detected(self):
        from xdsl.dialects.tensor import FromElementsOp
        _, a23 = make_tensor_2d([1.0]*6, 2, 3)
        _, a32 = make_tensor_2d([1.0]*6, 3, 2)
        result = check_shape_mismatch("add", a23, a32)
        self.assertIn("MISMATCH", result)
        print(f"\n[PASS] tensor<2x3xf32> + tensor<3x2xf32> -> {result}")

    def test_valid_transpose_shape(self):
        _, c = make_tensor_2d([1.0]*6, 2, 3)
        tr = TensorTransposeOp(c, TensorType(f32, [3, 2]))
        result = check_transpose_shape(c, tr.results[0])
        self.assertEqual(result, "VALID")
        print(f"\n[PASS] transpose<2x3> -> <3x2> -> {result}")

    def test_invalid_transpose_shape_detected(self):
        _, c = make_tensor_2d([1.0]*6, 2, 3)
        tr_bad = TensorTransposeOp(c, TensorType(f32, [2, 3]))  # wrong: not flipped
        result = check_transpose_shape(c, tr_bad.results[0])
        self.assertNotEqual(result, "VALID")
        print(f"\n[PASS] transpose<2x3> -> <2x3> (wrong) -> {result}")

    def test_valid_matmul_shape(self):
        _, c = make_tensor_2d([1.0]*6, 2, 3)
        _, d = make_tensor_2d([1.0]*6, 3, 2)
        mm = TensorMatmulOp(c, d, TensorType(f32, [2, 2]))
        result = check_matmul_shape(c, d, mm.results[0])
        self.assertEqual(result, "VALID")
        print(f"\n[PASS] matmul<2x3> @ <3x2> -> <2x2> -> {result}")

    def test_invalid_matmul_inner_dim_detected(self):
        _, c = make_tensor_2d([1.0]*6, 2, 3)
        _, bad = make_tensor_2d([1.0]*4, 2, 2)
        mm = TensorMatmulOp(c, bad, TensorType(f32, [2, 2]))
        result = check_matmul_shape(c, bad, mm.results[0])
        self.assertIn("MISMATCH", result)
        print(f"\n[PASS] matmul<2x3> @ <2x2> (bad inner dim) -> {result}")


# ═════════════════════════════════════════════════════════════════════════════
# 4. Optimization Passes
# ═════════════════════════════════════════════════════════════════════════════

class TestDeadCodeElimination(unittest.TestCase):
    def test_dce_removes_unused_constant(self):
        ctx = build_context()
        a    = ConstantOp(FloatAttr(2.0, f32), f32)
        b    = ConstantOp(FloatAttr(3.0, f32), f32)
        dead = ConstantOp(FloatAttr(99.0, f32), f32)   # never used
        add  = AddfOp(a.result, b.result)
        ret  = func.ReturnOp(add.result)

        block  = Block([a, b, dead, add, ret])
        module = ModuleOp([func.FuncOp("dce_test", ([], [f32]), Region([block]))])

        before = sprint(module)
        self.assertIn("9.900000e+01", before)

        DeadCodeElimination().apply(ctx, module)
        after = sprint(module)

        self.assertNotIn("9.900000e+01", after)
        print(f"\n[PASS] DCE removed unused constant 99.0")
        print(f"Before:\n{before}\nAfter:\n{after}")


class TestConstantFolding(unittest.TestCase):
    def test_fold_add(self):
        """tensor_ops.add(3.0, 4.0) should fold to arith.constant 7.0"""
        ctx = build_context()
        a   = ConstantOp(FloatAttr(3.0, f32), f32)
        b   = ConstantOp(FloatAttr(4.0, f32), f32)
        add = TensorAddOp(a.result, b.result)
        ret = func.ReturnOp(add.results[0])
        block  = Block([a, b, add, ret])
        module = ModuleOp([func.FuncOp("fold_add", ([], [f32]), Region([block]))])

        before = sprint(module)
        self.assertIn("tensor_ops.add", before)

        apply_passes(module, [ConstantFoldAdd()], ctx)
        DeadCodeElimination().apply(ctx, module)
        after = sprint(module)

        self.assertNotIn("tensor_ops.add", after)
        self.assertIn("7.000000e+00", after)
        print(f"\n[PASS] Constant folding: add(3,4) -> 7.0")
        print(f"Before:\n{before}\nAfter:\n{after}")

    def test_fold_mul(self):
        """tensor_ops.mul(6.0, 2.0) should fold to arith.constant 12.0"""
        ctx = build_context()
        a   = ConstantOp(FloatAttr(6.0, f32), f32)
        b   = ConstantOp(FloatAttr(2.0, f32), f32)
        mul = TensorMulOp(a.result, b.result)
        ret = func.ReturnOp(mul.results[0])
        block  = Block([a, b, mul, ret])
        module = ModuleOp([func.FuncOp("fold_mul", ([], [f32]), Region([block]))])

        apply_passes(module, [ConstantFoldMul()], ctx)
        DeadCodeElimination().apply(ctx, module)
        after = sprint(module)

        self.assertNotIn("tensor_ops.mul", after)
        self.assertIn("1.200000e+01", after)
        print(f"\n[PASS] Constant folding: mul(6,2) -> 12.0")
        print(f"After:\n{after}")

    def test_fold_sub(self):
        ctx = build_context()
        a   = ConstantOp(FloatAttr(10.0, f32), f32)
        b   = ConstantOp(FloatAttr(3.0, f32), f32)
        sub = TensorSubOp(a.result, b.result)
        ret = func.ReturnOp(sub.results[0])
        block  = Block([a, b, sub, ret])
        module = ModuleOp([func.FuncOp("fold_sub", ([], [f32]), Region([block]))])

        apply_passes(module, [ConstantFoldSub()], ctx)
        DeadCodeElimination().apply(ctx, module)
        after = sprint(module)

        self.assertNotIn("tensor_ops.sub", after)
        self.assertIn("7.000000e+00", after)
        print(f"\n[PASS] Constant folding: sub(10,3) -> 7.0")

    def test_fold_div(self):
        ctx = build_context()
        a   = ConstantOp(FloatAttr(9.0, f32), f32)
        b   = ConstantOp(FloatAttr(3.0, f32), f32)
        div = TensorDivOp(a.result, b.result)
        ret = func.ReturnOp(div.results[0])
        block  = Block([a, b, div, ret])
        module = ModuleOp([func.FuncOp("fold_div", ([], [f32]), Region([block]))])

        apply_passes(module, [ConstantFoldDiv()], ctx)
        DeadCodeElimination().apply(ctx, module)
        after = sprint(module)

        self.assertNotIn("tensor_ops.div", after)
        self.assertIn("3.000000e+00", after)
        print(f"\n[PASS] Constant folding: div(9,3) -> 3.0")

    def test_no_fold_without_constant_inputs(self):
        """tensor_ops.add on tensors (not scalar constants) must NOT fold."""
        ctx = build_context()
        t = TensorType(f32, [4])
        ops_a, a = make_tensor_1d([1.0, 2.0, 3.0, 4.0])
        ops_b, b = make_tensor_1d([5.0, 6.0, 7.0, 8.0])
        add = TensorAddOp(a, b)
        ret = func.ReturnOp(add.results[0])
        block  = Block(ops_a + ops_b + [add, ret])
        module = ModuleOp([func.FuncOp("no_fold", ([], [t]), Region([block]))])

        apply_passes(module, [ConstantFoldAdd()], ctx)
        after = sprint(module)

        self.assertIn("tensor_ops.add", after)
        print(f"\n[PASS] No folding for tensor operands (not scalar constants)")


class TestOpFusion(unittest.TestCase):
    def test_add_relu_fused_into_add_relu(self):
        """tensor_ops.add -> tensor_ops.relu must merge into tensor_ops.add_relu."""
        ctx = build_context()
        a    = ConstantOp(FloatAttr(3.0, f32), f32)
        b    = ConstantOp(FloatAttr(4.0, f32), f32)
        add  = TensorAddOp(a.result, b.result)
        relu = TensorReluOp(add.results[0])
        ret  = func.ReturnOp(relu.results[0])
        block  = Block([a, b, add, relu, ret])
        module = ModuleOp([func.FuncOp("fusion", ([], [f32]), Region([block]))])

        before = sprint(module)
        self.assertIn("tensor_ops.add", before)
        self.assertIn("tensor_ops.relu", before)
        self.assertNotIn("tensor_ops.add_relu", before)

        apply_passes(module, [FuseAddRelu()], ctx)
        after = sprint(module)

        self.assertNotIn("tensor_ops.add\"", after)
        self.assertNotIn("tensor_ops.relu", after)
        self.assertIn("tensor_ops.add_relu", after)
        print(f"\n[PASS] Op Fusion: add + relu -> add_relu")
        print(f"Before:\n{before}\nAfter:\n{after}")

    def test_no_fusion_when_add_has_multiple_uses(self):
        """If add.result has two live uses, the fusion guard must prevent merging.

        Both relu and mul consume add.results[0], and both are live (their results
        feed into sub which is returned). xdsl's greedy rewriter won't DCE either,
        so the use count is 2 and FuseAddRelu must not fire on relu.
        """
        ctx = build_context()
        t = TensorType(f32, [4])
        ops_a, a = make_tensor_1d([1.0, 2.0, 3.0, 4.0])
        ops_b, b = make_tensor_1d([2.0, 3.0, 4.0, 5.0])

        add  = TensorAddOp(a, b)
        relu = TensorReluOp(add.results[0])        # use 1 of add (live -> sub -> ret)
        mul  = TensorMulOp(add.results[0], a)      # use 2 of add (live -> sub -> ret)
        sub  = TensorSubOp(relu.results[0], mul.results[0])
        ret  = func.ReturnOp(sub.results[0])

        block  = Block(ops_a + ops_b + [add, relu, mul, sub, ret])
        module = ModuleOp([func.FuncOp("no_fusion", ([], [t]), Region([block]))])

        before = sprint(module)
        apply_passes(module, [FuseAddRelu()], ctx)
        after = sprint(module)

        self.assertNotIn("tensor_ops.add_relu", after)
        self.assertIn("tensor_ops.add", after)
        self.assertIn("tensor_ops.relu", after)
        print(f"\n[PASS] No fusion when add result has 2 live uses")
        print(f"Before:\n{before}\nAfter:\n{after}")


# ═════════════════════════════════════════════════════════════════════════════
# 5. Lowering Pass
# ═════════════════════════════════════════════════════════════════════════════

class TestLoweringPass(unittest.TestCase):
    def _lower_module(self, module: ModuleOp, ctx: Context):
        apply_passes(module, [
            LowerTensorAdd(), LowerTensorSub(), LowerTensorMul(), LowerTensorDiv(),
            LowerTensorRelu(), LowerTensorSigmoid(),
            LowerTensorAddRelu(), LowerTensorTranspose(), LowerTensorMatmul(),
        ], ctx)

    def test_add_lowers_to_arith_addf(self):
        ctx = build_context()
        t = TensorType(f32, [4])
        ops_a, a = make_tensor_1d([1.0, 2.0, 3.0, 4.0])
        ops_b, b = make_tensor_1d([5.0, 6.0, 7.0, 8.0])
        add = TensorAddOp(a, b)
        ret = func.ReturnOp(add.results[0])
        block  = Block(ops_a + ops_b + [add, ret])
        module = ModuleOp([func.FuncOp("lower_add", ([], [t]), Region([block]))])

        before = sprint(module)
        self.assertIn("tensor_ops.add", before)

        self._lower_module(module, ctx)
        after = sprint(module)

        self.assertNotIn("tensor_ops.add", after)
        self.assertIn("arith.addf", after)
        print(f"\n[PASS] tensor_ops.add -> arith.addf")
        print(f"Before:\n{before}\nAfter:\n{after}")

    def test_relu_lowers_to_maximumf(self):
        ctx = build_context()
        t = TensorType(f32, [4])
        ops_a, a = make_tensor_1d([-1.0, 0.0, 1.0, 2.0])
        relu = TensorReluOp(a)
        ret  = func.ReturnOp(relu.results[0])
        block  = Block(ops_a + [relu, ret])
        module = ModuleOp([func.FuncOp("lower_relu", ([], [t]), Region([block]))])

        self._lower_module(module, ctx)
        after = sprint(module)

        self.assertNotIn("tensor_ops.relu", after)
        self.assertIn("arith.maximumf", after)
        print(f"\n[PASS] tensor_ops.relu -> arith.maximumf")
        print(f"After:\n{after}")

    def test_sigmoid_lowers_to_arith_math(self):
        ctx = build_context()
        t = TensorType(f32, [4])
        ops_a, a = make_tensor_1d([0.0, 1.0, 2.0, -1.0])
        sig = TensorSigmoidOp(a)
        ret = func.ReturnOp(sig.results[0])
        block  = Block(ops_a + [sig, ret])
        module = ModuleOp([func.FuncOp("lower_sigmoid", ([], [t]), Region([block]))])

        self._lower_module(module, ctx)
        after = sprint(module)

        self.assertNotIn("tensor_ops.sigmoid", after)
        self.assertIn("math.exp", after)
        self.assertIn("arith.divf", after)
        print(f"\n[PASS] tensor_ops.sigmoid -> math.exp + arith.divf")
        print(f"After:\n{after}")

    def test_transpose_lowers_to_linalg(self):
        ctx = build_context()
        t_out = TensorType(f32, [3, 2])
        ops_a, a = make_tensor_2d([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3)
        tr  = TensorTransposeOp(a, t_out)
        ret = func.ReturnOp(tr.results[0])
        block  = Block(ops_a + [tr, ret])
        module = ModuleOp([func.FuncOp("lower_transpose", ([], [t_out]), Region([block]))])

        self._lower_module(module, ctx)
        after = sprint(module)

        self.assertNotIn("tensor_ops.transpose", after)
        self.assertIn("linalg.transpose", after)
        print(f"\n[PASS] tensor_ops.transpose -> linalg.transpose")
        print(f"After:\n{after}")

    def test_matmul_lowers_to_linalg(self):
        ctx = build_context()
        t_out = TensorType(f32, [2, 2])
        ops_a, a = make_tensor_2d([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3)
        ops_b, b = make_tensor_2d([7.0, 8.0, 9.0, 10.0, 11.0, 12.0], 3, 2)
        mm  = TensorMatmulOp(a, b, t_out)
        ret = func.ReturnOp(mm.results[0])
        block  = Block(ops_a + ops_b + [mm, ret])
        module = ModuleOp([func.FuncOp("lower_matmul", ([], [t_out]), Region([block]))])

        self._lower_module(module, ctx)
        after = sprint(module)

        self.assertNotIn("tensor_ops.matmul", after)
        self.assertIn("linalg.matmul", after)
        print(f"\n[PASS] tensor_ops.matmul -> linalg.matmul")
        print(f"After:\n{after}")

    def test_add_relu_fused_lowers_to_addf_maximumf(self):
        """Fused tensor_ops.add_relu must lower to addf + maximumf."""
        ctx = build_context()
        a      = ConstantOp(FloatAttr(3.0, f32), f32)
        b      = ConstantOp(FloatAttr(4.0, f32), f32)
        fused  = TensorAddReluOp(a.result, b.result)
        ret    = func.ReturnOp(fused.results[0])
        block  = Block([a, b, fused, ret])
        module = ModuleOp([func.FuncOp("lower_add_relu", ([], [f32]), Region([block]))])

        self._lower_module(module, ctx)
        after = sprint(module)

        self.assertNotIn("tensor_ops.add_relu", after)
        self.assertIn("arith.addf", after)
        self.assertIn("arith.maximumf", after)
        print(f"\n[PASS] tensor_ops.add_relu -> arith.addf + arith.maximumf")
        print(f"After:\n{after}")

    def test_all_ops_removed_after_full_lowering(self):
        """After lowering, zero tensor_ops.* ops should remain in IR."""
        ctx = build_context()
        t = TensorType(f32, [4])
        ops_a, a = make_tensor_1d([1.0, 2.0, 3.0, 4.0])
        ops_b, b = make_tensor_1d([5.0, 6.0, 7.0, 8.0])
        add  = TensorAddOp(a, b)
        relu = TensorReluOp(add.results[0])
        ret  = func.ReturnOp(relu.results[0])
        block  = Block(ops_a + ops_b + [add, relu, ret])
        module = ModuleOp([func.FuncOp("full_lower", ([], [t]), Region([block]))])

        self._lower_module(module, ctx)
        after = sprint(module)

        self.assertNotIn("tensor_ops.", after)
        print(f"\n[PASS] All tensor_ops.* ops eliminated after full lowering")


# ═════════════════════════════════════════════════════════════════════════════
# 6. End-to-End pipeline test
# ═════════════════════════════════════════════════════════════════════════════

class TestEndToEndPipeline(unittest.TestCase):
    def test_full_module_verifies(self):
        """The module built by ir_builder must pass MLIR verification."""
        from ir_builder import build_module
        ctx, module = build_module()
        module.verify()
        print(f"\n[PASS] Full module IR verifies (7 functions, all ops)")

    def test_pipeline_dce_fold_fuse_lower(self):
        """Run DCE -> constant folding -> fusion -> lowering on a fresh module."""
        ctx = build_context()
        a    = ConstantOp(FloatAttr(2.0, f32), f32)
        b    = ConstantOp(FloatAttr(3.0, f32), f32)
        dead = ConstantOp(FloatAttr(99.0, f32), f32)
        add  = TensorAddOp(a.result, b.result)
        relu = TensorReluOp(add.results[0])
        ret  = func.ReturnOp(relu.results[0])
        block  = Block([a, b, dead, add, relu, ret])
        module = ModuleOp([func.FuncOp("e2e", ([], [f32]), Region([block]))])

        before = sprint(module)

        # Pass 1: DCE
        DeadCodeElimination().apply(ctx, module)
        # Pass 2: Constant folding
        apply_passes(module, [ConstantFoldAdd()], ctx)
        # Pass 3: Op fusion (now add is gone so nothing to fuse — that's expected)
        apply_passes(module, [FuseAddRelu()], ctx)
        # Pass 4: Lowering
        apply_passes(module, [
            LowerTensorAdd(), LowerTensorRelu(), LowerTensorAddRelu()
        ], ctx)
        DeadCodeElimination().apply(ctx, module)

        after = sprint(module)

        self.assertNotIn("tensor_ops.", after)
        self.assertNotIn("9.900000e+01", after)
        print(f"\n[PASS] Full pipeline: DCE + fold + fuse + lower")
        print(f"Before:\n{before}\nAfter:\n{after}")


if __name__ == "__main__":
    print("=" * 60)
    print("  tensor_ops Dialect — Targeted Feature Tests")
    print("=" * 60)
    loader = unittest.TestLoader()
    suite  = loader.loadTestsFromModule(sys.modules[__name__])
    runner = unittest.TextTestRunner(verbosity=2, stream=sys.stdout)
    runner.run(suite)
