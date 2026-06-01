"""
example/04_passes.py
--------------------
Walk through the three optimization passes with clear before/after IR.

  Pass 1 — Dead Code Elimination
  Pass 2 — Constant Folding
  Pass 3 — Op Fusion (add + relu -> add_relu)

Run from the project root:
    python example/04_passes.py
"""
import sys
sys.path.insert(0, ".")

from xdsl.printer import Printer
from xdsl.dialects.builtin import ModuleOp, f32, FloatAttr, TensorType
from xdsl.dialects.arith import ConstantOp, AddfOp
from xdsl.dialects import func
from xdsl.ir import Block, Region
from xdsl.pattern_rewriter import GreedyRewritePatternApplier, PatternRewriteWalker
from xdsl.transforms.dead_code_elimination import DeadCodeElimination

from ir_builder import build_context
from dialect import TensorAddOp, TensorReluOp, TensorMulOp
from passes import (
    ConstantFoldAdd, ConstantFoldMul,
    FuseAddRelu,
)

printer = Printer(stream=sys.stdout)
SEP  = "-" * 54
SEP2 = "=" * 54


def print_module(module):
    printer.print_op(module)
    print()


def apply(module, patterns, ctx):
    greedy = GreedyRewritePatternApplier(patterns, ctx=ctx)
    PatternRewriteWalker(greedy).rewrite_module(module)


# ══════════════════════════════════════════════════════════
# Pass 1 — Dead Code Elimination
# ══════════════════════════════════════════════════════════

print("\n" + SEP2)
print("  Pass 1 — Dead Code Elimination (DCE)")
print(SEP2)
print("  The constant 99.0 is defined but its result is")
print("  never used. DCE removes it automatically.\n")

ctx1 = build_context()
a    = ConstantOp(FloatAttr(2.0, f32), f32)
b    = ConstantOp(FloatAttr(3.0, f32), f32)
dead = ConstantOp(FloatAttr(99.0, f32), f32)   # <-- never used
add  = AddfOp(a.result, b.result)
ret  = func.ReturnOp(add.result)
block  = Block([a, b, dead, add, ret])
module = ModuleOp([func.FuncOp("dce_demo", ([], [f32]), Region([block]))])

print("  BEFORE DCE:")
print(SEP)
print_module(module)

DeadCodeElimination().apply(ctx1, module)

print("  AFTER DCE  (arith.constant 9.9e+01 removed):")
print(SEP)
print_module(module)


# ══════════════════════════════════════════════════════════
# Pass 2 — Constant Folding
# ══════════════════════════════════════════════════════════

print(SEP2)
print("  Pass 2 — Constant Folding")
print(SEP2)
print("  Both inputs to add/mul are compile-time constants.")
print("  The ops are replaced with their pre-computed results.\n")
print("    tensor_ops.add(3.0, 4.0)  =>  arith.constant 7.0")
print("    tensor_ops.mul(6.0, 2.0)  =>  arith.constant 12.0\n")

ctx2 = build_context()
a2   = ConstantOp(FloatAttr(3.0, f32), f32)
b2   = ConstantOp(FloatAttr(4.0, f32), f32)
c2   = ConstantOp(FloatAttr(6.0, f32), f32)
d2   = ConstantOp(FloatAttr(2.0, f32), f32)
add2 = TensorAddOp(a2.result, b2.result)   # 3 + 4 = 7
mul2 = TensorMulOp(c2.result, d2.result)   # 6 * 2 = 12
ret2 = func.ReturnOp(add2.results[0])
block2  = Block([a2, b2, c2, d2, add2, mul2, ret2])
module2 = ModuleOp([func.FuncOp("fold_demo", ([], [f32]), Region([block2]))])

print("  BEFORE Constant Folding:")
print(SEP)
print_module(module2)

apply(module2, [ConstantFoldAdd(), ConstantFoldMul()], ctx2)
DeadCodeElimination().apply(ctx2, module2)

print("  AFTER Constant Folding:")
print(SEP)
print_module(module2)


# ══════════════════════════════════════════════════════════
# Pass 3 — Op Fusion
# ══════════════════════════════════════════════════════════

print(SEP2)
print("  Pass 3 — Op Fusion  (add + relu -> add_relu)")
print(SEP2)
print("  When tensor_ops.add is immediately followed by")
print("  tensor_ops.relu and the add result has only one")
print("  use, they merge into tensor_ops.add_relu.\n")

ctx3 = build_context()
a3   = ConstantOp(FloatAttr(3.0, f32), f32)
b3   = ConstantOp(FloatAttr(4.0, f32), f32)
add3 = TensorAddOp(a3.result, b3.result)
relu3 = TensorReluOp(add3.results[0])
ret3  = func.ReturnOp(relu3.results[0])
block3  = Block([a3, b3, add3, relu3, ret3])
module3 = ModuleOp([func.FuncOp("fuse_demo", ([], [f32]), Region([block3]))])

print("  BEFORE Op Fusion:")
print(SEP)
print_module(module3)

apply(module3, [FuseAddRelu()], ctx3)

print("  AFTER Op Fusion:")
print(SEP)
print_module(module3)
print("  Note: two separate ops collapsed into one fused op.")
print()
