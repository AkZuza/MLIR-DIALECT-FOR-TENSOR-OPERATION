"""
llvm_backend.py
---------------
Phase 8 — LLVM Backend: lower scalar arith/math ops to LLVM dialect.

Lowering map (scalar f32):
  arith.constant (f32)  ->  llvm.mlir.constant
  arith.addf             ->  llvm.fadd
  arith.subf             ->  llvm.fsub
  arith.mulf             ->  llvm.fmul
  arith.divf             ->  llvm.fdiv
  arith.negf             ->  llvm.fneg
  arith.maximumf (f32)   ->  llvm.call_intrinsic "llvm.maxnum.f32"
  math.exp (f32)         ->  llvm.call_intrinsic "llvm.exp.f32"
  func.return            ->  llvm.return
  func.func              ->  llvm.func

Note: LLVM dialect does not have tensor types; this pass operates on scalar
f32 computations. Tensor pipelines require bufferization before LLVM lowering.
"""

from xdsl.context import Context
from xdsl.dialects.builtin import Builtin, ModuleOp, f32, FloatAttr
from xdsl.dialects import arith as arith_dialect, func, math as math_dialect
from xdsl.dialects import llvm
from xdsl.ir import Block, Region
from xdsl.pattern_rewriter import (
    PatternRewriter, RewritePattern,
    PatternRewriteWalker, op_type_rewrite_pattern,
    GreedyRewritePatternApplier,
)
from xdsl.printer import Printer
import sys


# ── Lowering Patterns ─────────────────────────────────────────────────────────

class LowerArithConstToLLVM(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: arith_dialect.ConstantOp, rewriter: PatternRewriter):
        rewriter.replace_op(op, llvm.ConstantOp(op.value, op.result.type))


class LowerArithAddfToLLVM(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: arith_dialect.AddfOp, rewriter: PatternRewriter):
        rewriter.replace_op(op, llvm.FAddOp(op.lhs, op.rhs))


class LowerArithSubfToLLVM(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: arith_dialect.SubfOp, rewriter: PatternRewriter):
        rewriter.replace_op(op, llvm.FSubOp(op.lhs, op.rhs))


class LowerArithMulfToLLVM(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: arith_dialect.MulfOp, rewriter: PatternRewriter):
        rewriter.replace_op(op, llvm.FMulOp(op.lhs, op.rhs))


class LowerArithDivfToLLVM(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: arith_dialect.DivfOp, rewriter: PatternRewriter):
        rewriter.replace_op(op, llvm.FDivOp(op.lhs, op.rhs))


class LowerArithNegfToLLVM(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: arith_dialect.NegfOp, rewriter: PatternRewriter):
        rewriter.replace_op(op, llvm.FNegOp(op.operand))


class LowerArithMaximumfToLLVM(RewritePattern):
    """arith.maximumf -> llvm.call_intrinsic "llvm.maxnum.f32" """
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: arith_dialect.MaximumfOp, rewriter: PatternRewriter):
        intr = llvm.CallIntrinsicOp("llvm.maxnum.f32", [op.lhs, op.rhs], [f32])
        rewriter.replace_op(op, intr)


class LowerMathExpToLLVM(RewritePattern):
    """math.exp -> llvm.call_intrinsic "llvm.exp.f32" """
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: math_dialect.ExpOp, rewriter: PatternRewriter):
        intr = llvm.CallIntrinsicOp("llvm.exp.f32", [op.operand], [f32])
        rewriter.replace_op(op, intr)


class LowerFuncReturnToLLVM(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: func.ReturnOp, rewriter: PatternRewriter):
        val = op.arguments[0] if op.arguments else None
        rewriter.replace_op(op, llvm.ReturnOp(val))


class LowerFuncOpToLLVM(RewritePattern):
    """func.func -> llvm.func  (moves the body region)"""
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: func.FuncOp, rewriter: PatternRewriter):
        ftype = op.function_type
        ret_types = list(ftype.outputs.data)
        arg_types = list(ftype.inputs.data)
        ret_type = ret_types[0] if ret_types else llvm.LLVMVoidType()
        llvm_func_type = llvm.LLVMFunctionType(arg_types, ret_type)
        new_region = Region()
        op.body.move_blocks(new_region)
        llvm_fn = llvm.FuncOp(
            op.sym_name.data, llvm_func_type,
            sym_visibility="public", body=new_region,
        )
        rewriter.replace_op(op, llvm_fn)


ALL_LLVM_PATTERNS = [
    LowerFuncReturnToLLVM(),
    LowerArithConstToLLVM(),
    LowerArithAddfToLLVM(),
    LowerArithSubfToLLVM(),
    LowerArithMulfToLLVM(),
    LowerArithDivfToLLVM(),
    LowerArithNegfToLLVM(),
    LowerArithMaximumfToLLVM(),
    LowerMathExpToLLVM(),
    LowerFuncOpToLLVM(),
]


# ── Context ───────────────────────────────────────────────────────────────────

def build_llvm_context() -> Context:
    ctx = Context()
    ctx.load_dialect(Builtin)
    ctx.load_dialect(arith_dialect.Arith)
    ctx.load_dialect(func.Func)
    ctx.load_dialect(math_dialect.Math)
    ctx.load_dialect(llvm.LLVM)
    return ctx


def apply_llvm_lowering(module: ModuleOp, ctx: Context):
    greedy = GreedyRewritePatternApplier(ALL_LLVM_PATTERNS, ctx=ctx)
    PatternRewriteWalker(greedy).rewrite_module(module)


# ── Demo Builders ─────────────────────────────────────────────────────────────

def _build_relu_arith() -> tuple[ModuleOp, Context]:
    """relu(3.0 + 4.0) in arith scalar IR."""
    ctx = build_llvm_context()
    a    = arith_dialect.ConstantOp(FloatAttr(3.0, f32), f32)
    b    = arith_dialect.ConstantOp(FloatAttr(4.0, f32), f32)
    zero = arith_dialect.ConstantOp(FloatAttr(0.0, f32), f32)
    add  = arith_dialect.AddfOp(a.result, b.result)
    relu = arith_dialect.MaximumfOp(add.result, zero.result)
    ret  = func.ReturnOp(relu.result)
    block  = Block([a, b, zero, add, relu, ret])
    module = ModuleOp([func.FuncOp("relu_demo", ([], [f32]), Region([block]))])
    return module, ctx


def _build_sigmoid_arith() -> tuple[ModuleOp, Context]:
    """sigmoid(1.5) = 1/(1+exp(-1.5)) in arith+math scalar IR."""
    ctx    = build_llvm_context()
    x      = arith_dialect.ConstantOp(FloatAttr(1.5, f32), f32)
    one    = arith_dialect.ConstantOp(FloatAttr(1.0, f32), f32)
    neg_x  = arith_dialect.NegfOp(x.result)
    exp_nx = math_dialect.ExpOp(neg_x.result)
    denom  = arith_dialect.AddfOp(one.result, exp_nx.result)
    sig    = arith_dialect.DivfOp(one.result, denom.result)
    ret    = func.ReturnOp(sig.result)
    block  = Block([x, one, neg_x, exp_nx, denom, sig, ret])
    module = ModuleOp([func.FuncOp("sigmoid_demo", ([], [f32]), Region([block]))])
    return module, ctx


def _build_ml_scalar_arith() -> tuple[ModuleOp, Context]:
    """Scalar ML step: relu(inp * weight) + bias  with inp=2.0, weight=1.0, bias=0.5."""
    ctx    = build_llvm_context()
    inp    = arith_dialect.ConstantOp(FloatAttr(2.0, f32), f32)
    weight = arith_dialect.ConstantOp(FloatAttr(1.0, f32), f32)
    bias   = arith_dialect.ConstantOp(FloatAttr(0.5, f32), f32)
    zero   = arith_dialect.ConstantOp(FloatAttr(0.0, f32), f32)
    mul    = arith_dialect.MulfOp(inp.result, weight.result)
    relu   = arith_dialect.MaximumfOp(mul.result, zero.result)
    add    = arith_dialect.AddfOp(relu.result, bias.result)
    ret    = func.ReturnOp(add.result)
    block  = Block([inp, weight, bias, zero, mul, relu, add, ret])
    module = ModuleOp([func.FuncOp("ml_scalar_demo", ([], [f32]), Region([block]))])
    return module, ctx


# ── Demo Functions ────────────────────────────────────────────────────────────

def run_llvm_relu_demo(printer: Printer):
    module, ctx = _build_relu_arith()
    print("  relu(3.0 + 4.0)  —  arith scalar IR:")
    print("  " + "-" * 52)
    printer.print_op(module)
    print("\n")
    apply_llvm_lowering(module, ctx)
    print("  After LLVM lowering:")
    print("  " + "-" * 52)
    printer.print_op(module)
    print()


def run_llvm_sigmoid_demo(printer: Printer):
    module, ctx = _build_sigmoid_arith()
    print("  sigmoid(1.5)  —  arith+math scalar IR:")
    print("  " + "-" * 52)
    printer.print_op(module)
    print("\n")
    apply_llvm_lowering(module, ctx)
    print("  After LLVM lowering:")
    print("  " + "-" * 52)
    printer.print_op(module)
    print()


def run_llvm_full_pipeline_demo(printer: Printer):
    module, ctx = _build_ml_scalar_arith()
    print("  relu(inp * weight) + bias  —  arith scalar IR:")
    print("  " + "-" * 52)
    printer.print_op(module)
    print("\n")
    apply_llvm_lowering(module, ctx)
    print("  After LLVM lowering  (ready for llc / LLVM backend):")
    print("  " + "-" * 52)
    printer.print_op(module)
    print()
