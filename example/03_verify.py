"""
example/03_verify.py
--------------------
Demonstrate IR verification and shape safety checking.

Shows:
  - Valid IR passing module.verify()
  - Shape mismatch detection for binary ops
  - Shape validation for transpose and matmul

Run from the project root:
    python example/03_verify.py
"""
import sys
sys.path.insert(0, ".")

from xdsl.printer import Printer
from xdsl.dialects.builtin import ModuleOp, f32, FloatAttr, TensorType
from xdsl.dialects.arith import ConstantOp
from xdsl.dialects.tensor import FromElementsOp
from xdsl.dialects import func
from xdsl.ir import Block, Region

from ir_builder import build_context, make_tensor_1d, make_tensor_2d
from dialect import TensorAddOp, TensorReluOp, TensorTransposeOp, TensorMatmulOp
from verifier import check_shape_mismatch, check_transpose_shape, check_matmul_shape

printer = Printer(stream=sys.stdout)
ctx = build_context()

SEP = "-" * 54

# ── Part 1: Valid IR verification ─────────────────────────────────

print("\n" + "=" * 54)
print("  Part 1 — Valid IR passes module.verify()")
print("=" * 54)

t4 = TensorType(f32, [4])
ops_a, a = make_tensor_1d([1.0, 2.0, 3.0, 4.0])
ops_b, b = make_tensor_1d([5.0, 6.0, 7.0, 8.0])
add  = TensorAddOp(a, b)
relu = TensorReluOp(add.results[0])
ret  = func.ReturnOp(relu.results[0])

block  = Block(ops_a + ops_b + [add, relu, ret])
module = ModuleOp([func.FuncOp("valid_fn", ([], [t4]), Region([block]))])

print(SEP)
printer.print_op(module)
print()

try:
    module.verify()
    print("  [PASS] module.verify() — IR is valid")
    print("         All SSA values defined before use.")
    print("         All operand types consistent.")
except Exception as e:
    print(f"  [FAIL] {e}")


# ── Part 2: Shape mismatch checker ────────────────────────────────

print("\n" + "=" * 54)
print("  Part 2 — Shape mismatch detection")
print("=" * 54)

def show(label, result):
    icon = "[VALID]   " if result == "VALID" else "[CAUGHT]  "
    print(f"  {icon} {label}")
    if result != "VALID":
        print(f"            -> {result}")

# Binary op checks
_, a4 = make_tensor_1d([1.0, 2.0, 3.0, 4.0])
_, b4 = make_tensor_1d([5.0, 6.0, 7.0, 8.0])

t8 = TensorType(f32, [8])
c8 = [ConstantOp(FloatAttr(1.0, f32), f32) for _ in range(8)]
b8 = FromElementsOp(*[c.result for c in c8], result_type=t8)

_, a23 = make_tensor_2d([1.0]*6, 2, 3)
_, a32 = make_tensor_2d([1.0]*6, 3, 2)

print()
show("tensor<4xf32>   + tensor<4xf32>   (matching)",    check_shape_mismatch("add", a4, b4))
show("tensor<4xf32>   + tensor<8xf32>   (size differs)", check_shape_mismatch("add", a4, b8.result))
show("tensor<2x3xf32> + tensor<3x2xf32> (shape differs)", check_shape_mismatch("add", a23, a32))

# Transpose checks
_, c23 = make_tensor_2d([1.0]*6, 2, 3)
tr_ok  = TensorTransposeOp(c23, TensorType(f32, [3, 2]))
tr_bad = TensorTransposeOp(c23, TensorType(f32, [2, 3]))

print()
show("transpose<2x3> -> <3x2>  (correct flip)",  check_transpose_shape(c23, tr_ok.results[0]))
show("transpose<2x3> -> <2x3>  (not flipped)",   check_transpose_shape(c23, tr_bad.results[0]))

# Matmul checks
_, lhs = make_tensor_2d([1.0]*6, 2, 3)
_, rhs_ok  = make_tensor_2d([1.0]*6, 3, 2)
_, rhs_bad = make_tensor_2d([1.0]*4, 2, 2)

mm_ok  = TensorMatmulOp(lhs, rhs_ok,  TensorType(f32, [2, 2]))
mm_bad = TensorMatmulOp(lhs, rhs_bad, TensorType(f32, [2, 2]))

print()
show("matmul<2x3> @ <3x2> -> <2x2>  (valid)",             check_matmul_shape(lhs, rhs_ok,  mm_ok.results[0]))
show("matmul<2x3> @ <2x2> -> <2x2>  (inner dim mismatch)", check_matmul_shape(lhs, rhs_bad, mm_bad.results[0]))

print()
