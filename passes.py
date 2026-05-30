"""
passes.py
---------
All optimization and lowering passes for tensor_ops dialect.

Pass 1 — Dead Code Elimination (DCE)
  Removes ops whose results are never used.

Pass 2 — Constant Folding
  If both inputs to tensor_ops.add/sub/mul/div are arith.constant,
  compute the result at compile time and replace with a single constant.

Pass 3 — Op Fusion
  Detects tensor_ops.add immediately followed by tensor_ops.relu
  (where add result has exactly one use) and merges into tensor_ops.add_relu.

Pass 4 — Lowering (tensor_ops -> arith/math/tensor)
  tensor_ops.add       ->  arith.addf
  tensor_ops.sub       ->  arith.subf
  tensor_ops.mul       ->  arith.mulf
  tensor_ops.div       ->  arith.divf
  tensor_ops.relu      ->  arith.constant(0.0) + arith.maximumf
  tensor_ops.sigmoid   ->  arith.negf + math.exp + arith.addf + arith.divf
  tensor_ops.transpose ->  tensor.transpose
  tensor_ops.matmul    ->  tensor.matmul
  tensor_ops.add_relu  ->  arith.addf + arith.maximumf (fused lowering)
"""

from xdsl.context import Context
from xdsl.dialects.builtin import ModuleOp, f32, FloatAttr, TensorType, DenseArrayBase, i64
from xdsl.dialects.arith import (
    ConstantOp, AddfOp, SubfOp, MulfOp, DivfOp, MaximumfOp, NegfOp
)
from xdsl.dialects.math import ExpOp
from xdsl.dialects.tensor import Tensor as TensorDialect, FromElementsOp
from xdsl.dialects.linalg.ops import TransposeOp, MatmulOp
from xdsl.dialects import func
from xdsl.ir import Block, Region
from xdsl.transforms.dead_code_elimination import DeadCodeElimination
from xdsl.pattern_rewriter import (
    PatternRewriter, RewritePattern,
    PatternRewriteWalker, op_type_rewrite_pattern,
    GreedyRewritePatternApplier, InsertPoint
)
from xdsl.printer import Printer
import sys

from dialect import (
    TensorAddOp, TensorSubOp, TensorMulOp, TensorDivOp,
    TensorReluOp, TensorSigmoidOp,
    TensorTransposeOp, TensorMatmulOp,
    TensorAddReluOp
)
from ir_builder import build_context, make_tensor_1d, make_tensor_2d


def make_zero_tensor(shape: list[int]):
    num_elements = 1
    for dim in shape:
        num_elements *= dim
    consts = [ConstantOp(FloatAttr(0.0, f32), f32) for _ in range(num_elements)]
    init = FromElementsOp(*[c.result for c in consts], result_type=TensorType(f32, shape))
    return consts + [init], init.result


# ── Pass 2: Constant Folding ──────────────────────────────────────────────────

class ConstantFoldAdd(RewritePattern):
    """Fold tensor_ops.add(c1, c2) -> arith.constant(c1+c2)"""
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: TensorAddOp, rewriter: PatternRewriter):
        lhs_op = op.lhs.owner
        rhs_op = op.rhs.owner
        if isinstance(lhs_op, ConstantOp) and isinstance(rhs_op, ConstantOp):
            lv = lhs_op.value.value.data
            rv = rhs_op.value.value.data
            rewriter.replace_op(op, ConstantOp(FloatAttr(lv + rv, f32), f32))

class ConstantFoldSub(RewritePattern):
    """Fold tensor_ops.sub(c1, c2) -> arith.constant(c1-c2)"""
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: TensorSubOp, rewriter: PatternRewriter):
        lhs_op = op.lhs.owner
        rhs_op = op.rhs.owner
        if isinstance(lhs_op, ConstantOp) and isinstance(rhs_op, ConstantOp):
            lv = lhs_op.value.value.data
            rv = rhs_op.value.value.data
            rewriter.replace_op(op, ConstantOp(FloatAttr(lv - rv, f32), f32))

class ConstantFoldMul(RewritePattern):
    """Fold tensor_ops.mul(c1, c2) -> arith.constant(c1*c2)"""
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: TensorMulOp, rewriter: PatternRewriter):
        lhs_op = op.lhs.owner
        rhs_op = op.rhs.owner
        if isinstance(lhs_op, ConstantOp) and isinstance(rhs_op, ConstantOp):
            lv = lhs_op.value.value.data
            rv = rhs_op.value.value.data
            rewriter.replace_op(op, ConstantOp(FloatAttr(lv * rv, f32), f32))

class ConstantFoldDiv(RewritePattern):
    """Fold tensor_ops.div(c1, c2) -> arith.constant(c1/c2)"""
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: TensorDivOp, rewriter: PatternRewriter):
        lhs_op = op.lhs.owner
        rhs_op = op.rhs.owner
        if isinstance(lhs_op, ConstantOp) and isinstance(rhs_op, ConstantOp):
            lv = lhs_op.value.value.data
            rv = rhs_op.value.value.data
            if rv != 0.0:
                rewriter.replace_op(op, ConstantOp(FloatAttr(lv / rv, f32), f32))


# ── Pass 3: Op Fusion ─────────────────────────────────────────────────────────

class FuseAddRelu(RewritePattern):
    """
    Fuse tensor_ops.add -> tensor_ops.relu into tensor_ops.add_relu
    Only fuses when the add result has exactly one use (the relu).
    """
    @op_type_rewrite_pattern
    def match_and_rewrite(self, relu: TensorReluOp, rewriter: PatternRewriter):
        inp_op = relu.inp.owner
        if isinstance(inp_op, TensorAddOp) and len(list(inp_op.results[0].uses)) == 1:
            fused = TensorAddReluOp(inp_op.lhs, inp_op.rhs)
            rewriter.replace_op(relu, fused)
            rewriter.erase_op(inp_op)


# ── Pass 4: Lowering Patterns ─────────────────────────────────────────────────

class LowerTensorAdd(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: TensorAddOp, rewriter: PatternRewriter):
        rewriter.replace_op(op, AddfOp(op.lhs, op.rhs))

class LowerTensorSub(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: TensorSubOp, rewriter: PatternRewriter):
        rewriter.replace_op(op, SubfOp(op.lhs, op.rhs))

class LowerTensorMul(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: TensorMulOp, rewriter: PatternRewriter):
        rewriter.replace_op(op, MulfOp(op.lhs, op.rhs))

class LowerTensorDiv(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: TensorDivOp, rewriter: PatternRewriter):
        rewriter.replace_op(op, DivfOp(op.lhs, op.rhs))

class LowerTensorRelu(RewritePattern):
    """relu(x) = maximumf(x, 0.0)"""
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: TensorReluOp, rewriter: PatternRewriter):
        zero = ConstantOp(FloatAttr(0.0, f32), f32)
        rewriter.insert_op(zero, InsertPoint.before(op))
        rewriter.replace_op(op, MaximumfOp(op.inp, zero.result))

class LowerTensorSigmoid(RewritePattern):
    """sigmoid(x) = 1 / (1 + exp(-x))"""
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: TensorSigmoidOp, rewriter: PatternRewriter):
        one    = ConstantOp(FloatAttr(1.0, f32), f32)
        neg_x  = NegfOp(op.inp)
        exp_nx = ExpOp(neg_x.result)
        denom  = AddfOp(one.result, exp_nx.result)
        sig    = DivfOp(one.result, denom.result)
        for new_op in [one, neg_x, exp_nx, denom]:
            rewriter.insert_op(new_op, InsertPoint.before(op))
        rewriter.replace_op(op, sig)

class LowerTensorAddRelu(RewritePattern):
    """Fused add_relu lowering: addf + maximumf(result, 0.0)"""
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: TensorAddReluOp, rewriter: PatternRewriter):
        add  = AddfOp(op.lhs, op.rhs)
        zero = ConstantOp(FloatAttr(0.0, f32), f32)
        relu = MaximumfOp(add.result, zero.result)
        rewriter.insert_op(add,  InsertPoint.before(op))
        rewriter.insert_op(zero, InsertPoint.before(op))
        rewriter.replace_op(op, relu)


class LowerTensorTranspose(RewritePattern):
    """Lower transpose to the standard linalg.transpose op."""
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: TensorTransposeOp, rewriter: PatternRewriter):
        result_shape = list(op.res.type.get_shape())
        zero_ops, init = make_zero_tensor(result_shape)
        permutation = DenseArrayBase.from_list(i64, [1, 0])
        transpose = TransposeOp(op.inp, init, permutation)
        for zero_op in zero_ops:
            rewriter.insert_op(zero_op, InsertPoint.before(op))
        rewriter.replace_op(op, transpose)


class LowerTensorMatmul(RewritePattern):
    """Lower matrix multiplication to the standard linalg.matmul op."""
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: TensorMatmulOp, rewriter: PatternRewriter):
        init_shape = list(op.res.type.get_shape())
        zero_ops, init = make_zero_tensor(init_shape)
        matmul = MatmulOp(inputs=(op.lhs, op.rhs), outputs=(init,))
        for zero_op in zero_ops:
            rewriter.insert_op(zero_op, InsertPoint.before(op))
        rewriter.replace_op(op, matmul)


# ── Demo Functions ────────────────────────────────────────────────────────────

def run_dce_demo(ctx: Context, printer: Printer):
    from xdsl.dialects.arith import AddfOp
    a    = ConstantOp(FloatAttr(2.0, f32), f32)
    b    = ConstantOp(FloatAttr(3.0, f32), f32)
    dead = ConstantOp(FloatAttr(99.0, f32), f32)
    add  = AddfOp(a.result, b.result)
    ret  = func.ReturnOp(add.result)
    block  = Block([a, b, dead, add, ret])
    module = ModuleOp([func.FuncOp("dce_demo", ([], [f32]), Region([block]))])

    print("  Before DCE:")
    print("  " + "-" * 52)
    printer.print_op(module)
    print("\n")
    DeadCodeElimination().apply(ctx, module)
    print("  After DCE  (99.0 constant removed — never used):")
    print("  " + "-" * 52)
    printer.print_op(module)
    print()


def run_constant_folding_demo(ctx: Context, printer: Printer):
    a   = ConstantOp(FloatAttr(3.0, f32), f32)
    b   = ConstantOp(FloatAttr(4.0, f32), f32)
    c   = ConstantOp(FloatAttr(6.0, f32), f32)
    d   = ConstantOp(FloatAttr(2.0, f32), f32)
    add = TensorAddOp(a.result, b.result)   # 3+4 = 7
    mul = TensorMulOp(c.result, d.result)   # 6*2 = 12
    ret = func.ReturnOp(add.results[0])
    block  = Block([a, b, c, d, add, mul, ret])
    module = ModuleOp([func.FuncOp("cf_demo", ([], [f32]), Region([block]))])

    print("  Before Constant Folding:")
    print("  " + "-" * 52)
    printer.print_op(module)
    print("\n")

    greedy = GreedyRewritePatternApplier(
        [ConstantFoldAdd(), ConstantFoldSub(), ConstantFoldMul(), ConstantFoldDiv()],
        ctx=ctx
    )
    PatternRewriteWalker(greedy).rewrite_module(module)
    DeadCodeElimination().apply(ctx, module)

    print("  After Constant Folding (ops computed at compile time):")
    print("  " + "-" * 52)
    printer.print_op(module)
    print()


def run_op_fusion_demo(ctx: Context, printer: Printer):
    a    = ConstantOp(FloatAttr(3.0, f32), f32)
    b    = ConstantOp(FloatAttr(4.0, f32), f32)
    add  = TensorAddOp(a.result, b.result)
    relu = TensorReluOp(add.results[0])
    ret  = func.ReturnOp(relu.results[0])
    block  = Block([a, b, add, relu, ret])
    module = ModuleOp([func.FuncOp("fusion_demo", ([], [f32]), Region([block]))])

    print("  Before Op Fusion:")
    print("  " + "-" * 52)
    printer.print_op(module)
    print("\n")

    greedy = GreedyRewritePatternApplier([FuseAddRelu()], ctx=ctx)
    PatternRewriteWalker(greedy).rewrite_module(module)

    print("  After Op Fusion (add + relu -> add_relu):")
    print("  " + "-" * 52)
    printer.print_op(module)
    print()


def run_lowering_demo(ctx: Context, printer: Printer):
    t = TensorType(f32, [4])
    ops_a, a = make_tensor_1d([1.0, 2.0, 3.0, 4.0])
    ops_b, b = make_tensor_1d([5.0, 6.0, 7.0, 8.0])
    ops_c, c = make_tensor_2d([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3)
    ops_d, d = make_tensor_2d([7.0, 8.0, 9.0, 10.0, 11.0, 12.0], 3, 2)
    add  = TensorAddOp(a, b)
    sub  = TensorSubOp(a, b)
    div  = TensorDivOp(a, b)
    relu = TensorReluOp(add.results[0])
    sig  = TensorSigmoidOp(b)
    tr   = TensorTransposeOp(c, TensorType(f32, [3, 2]))
    mm   = TensorMatmulOp(c, d, TensorType(f32, [2, 2]))
    ret  = func.ReturnOp(relu.results[0])
    all_ops = ops_a + ops_b + ops_c + ops_d + [add, sub, div, relu, sig, tr, mm, ret]
    block  = Block(all_ops)
    module = ModuleOp([func.FuncOp("lowering_demo", ([], [t]), Region([block]))])

    print("  Before Lowering (custom tensor_ops):")
    print("  " + "-" * 52)
    printer.print_op(module)
    print("\n")

    greedy = GreedyRewritePatternApplier([
        LowerTensorAdd(), LowerTensorSub(), LowerTensorMul(),
        LowerTensorDiv(), LowerTensorRelu(), LowerTensorSigmoid(),
        LowerTensorAddRelu(), LowerTensorTranspose(), LowerTensorMatmul(),
    ], ctx=ctx)
    PatternRewriteWalker(greedy).rewrite_module(module)

    print("  After Lowering (standard arith + math/tensor dialect):")
    print("  " + "-" * 52)
    printer.print_op(module)
    print()