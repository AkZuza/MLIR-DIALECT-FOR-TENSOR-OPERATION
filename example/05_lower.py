"""
example/05_lower.py
-------------------
Demonstrate the lowering pass: custom tensor_ops -> standard MLIR dialects.

Before lowering: tensor_ops.add / relu / sigmoid / transpose / matmul
After  lowering: arith.addf / maximumf / math.exp / linalg.transpose / linalg.matmul

Every tensor_ops.* op is erased. Only standard MLIR dialect ops remain.

Run from the project root:
    python example/05_lower.py
"""
import sys
sys.path.insert(0, ".")

from xdsl.printer import Printer
from xdsl.dialects.builtin import ModuleOp, f32, TensorType
from xdsl.dialects import func
from xdsl.ir import Block, Region
from xdsl.pattern_rewriter import GreedyRewritePatternApplier, PatternRewriteWalker

from ir_builder import build_context, make_tensor_1d, make_tensor_2d
from dialect import (
    TensorAddOp, TensorSubOp, TensorMulOp, TensorDivOp,
    TensorReluOp, TensorSigmoidOp,
    TensorTransposeOp, TensorMatmulOp,
)
from passes import (
    LowerTensorAdd, LowerTensorSub, LowerTensorMul, LowerTensorDiv,
    LowerTensorRelu, LowerTensorSigmoid,
    LowerTensorTranspose, LowerTensorMatmul,
    LowerTensorAddRelu,
)

printer = Printer(stream=sys.stdout)
SEP  = "-" * 58
SEP2 = "=" * 58

ALL_LOWERING_PATTERNS = [
    LowerTensorAdd(), LowerTensorSub(), LowerTensorMul(), LowerTensorDiv(),
    LowerTensorRelu(), LowerTensorSigmoid(),
    LowerTensorAddRelu(), LowerTensorTranspose(), LowerTensorMatmul(),
]


def apply_lowering(module, ctx):
    greedy = GreedyRewritePatternApplier(ALL_LOWERING_PATTERNS, ctx=ctx)
    PatternRewriteWalker(greedy).rewrite_module(module)


# ── Build a module with all ops ───────────────────────────────────

ctx = build_context()
t4  = TensorType(f32, [4])

ops_a, a = make_tensor_1d([1.0, 2.0, 3.0, 4.0])
ops_b, b = make_tensor_1d([5.0, 6.0, 7.0, 8.0])
ops_c, c = make_tensor_2d([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3)
ops_d, d = make_tensor_2d([7.0, 8.0, 9.0, 10.0, 11.0, 12.0], 3, 2)

add  = TensorAddOp(a, b)
sub  = TensorSubOp(a, b)
mul  = TensorMulOp(a, b)
div  = TensorDivOp(a, b)
relu = TensorReluOp(add.results[0])
sig  = TensorSigmoidOp(b)
tr   = TensorTransposeOp(c, TensorType(f32, [3, 2]))
mm   = TensorMatmulOp(c, d, TensorType(f32, [2, 2]))
ret  = func.ReturnOp(relu.results[0])

all_ops = ops_a + ops_b + ops_c + ops_d + [add, sub, mul, div, relu, sig, tr, mm, ret]
block  = Block(all_ops)
module = ModuleOp([func.FuncOp("lowering_demo", ([], [t4]), Region([block]))])

# ── Print before ──────────────────────────────────────────────────

print("\n" + SEP2)
print("  Lowering Pass — tensor_ops -> arith + math + linalg")
print(SEP2)
print("""
  Lowering map:
    tensor_ops.add       ->  arith.addf
    tensor_ops.sub       ->  arith.subf
    tensor_ops.mul       ->  arith.mulf
    tensor_ops.div       ->  arith.divf
    tensor_ops.relu      ->  arith.maximumf (with 0.0 constant)
    tensor_ops.sigmoid   ->  arith.negf + math.exp + arith.addf + arith.divf
    tensor_ops.transpose ->  linalg.transpose
    tensor_ops.matmul    ->  linalg.matmul
""")

print("  BEFORE Lowering  (custom tensor_ops dialect):")
print(SEP)
printer.print_op(module)
print()

# ── Apply lowering ────────────────────────────────────────────────

apply_lowering(module, ctx)

print("  AFTER Lowering  (standard arith + math + linalg):")
print(SEP)
printer.print_op(module)
print()

# ── Verify no tensor_ops.* remain ────────────────────────────────

import io
buf = io.StringIO()
Printer(stream=buf).print_op(module)
leftover = [line for line in buf.getvalue().splitlines() if "tensor_ops." in line]

if leftover:
    print(f"  [WARN] {len(leftover)} tensor_ops.* op(s) still present!")
    for l in leftover:
        print(f"    {l.strip()}")
else:
    print("  [OK] All tensor_ops.* ops eliminated — only standard MLIR remains.")
print()
