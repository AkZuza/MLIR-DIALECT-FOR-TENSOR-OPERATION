"""
example/02_ir_build.py
----------------------
Build MLIR IR using the tensor_ops dialect and print it.

Shows:
  - 1D tensor operations  (add, relu)
  - 2D tensor operations  (transpose, matmul)
  - A simple ML forward pass (mul → relu → add)

Run from the project root:
    python example/02_ir_build.py
"""
import sys
sys.path.insert(0, ".")

from xdsl.printer import Printer
from xdsl.dialects.builtin import ModuleOp, f32, TensorType
from xdsl.dialects import func
from xdsl.ir import Block, Region

from ir_builder import build_context, make_tensor_1d, make_tensor_2d
from dialect import (
    TensorAddOp, TensorReluOp,
    TensorTransposeOp, TensorMatmulOp,
    TensorMulOp,
)

printer = Printer(stream=sys.stdout)
ctx = build_context()

SEP = "-" * 54


# ── Example 1: 1D add + relu ──────────────────────────────────────

print("\n" + "=" * 54)
print("  Example 1 — tensor<4xf32>: add then relu")
print("=" * 54)
print("  Input A : [1, 2, 3, 4]")
print("  Input B : [5, 6, 7, 8]")
print("  Ops     : add(A, B)  →  relu(result)")
print(SEP)

t4 = TensorType(f32, [4])
ops_a, a = make_tensor_1d([1.0, 2.0, 3.0, 4.0])
ops_b, b = make_tensor_1d([5.0, 6.0, 7.0, 8.0])
add  = TensorAddOp(a, b)
relu = TensorReluOp(add.results[0])
ret  = func.ReturnOp(relu.results[0])

block  = Block(ops_a + ops_b + [add, relu, ret])
module = ModuleOp([func.FuncOp("add_relu_example", ([], [t4]), Region([block]))])
printer.print_op(module)


# ── Example 2: 2D transpose ───────────────────────────────────────

print("\n" + "=" * 54)
print("  Example 2 — tensor<2x3xf32> transpose → tensor<3x2xf32>")
print("=" * 54)
print("  Input : [[1,2,3],      Result shape: [[_, _],")
print("           [4,5,6]]                    [_, _],")
print("                                       [_, _]]")
print(SEP)

t_in  = TensorType(f32, [2, 3])
t_out = TensorType(f32, [3, 2])
ops_c, c = make_tensor_2d([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3)
tr  = TensorTransposeOp(c, t_out)
ret = func.ReturnOp(tr.results[0])

block  = Block(ops_c + [tr, ret])
module = ModuleOp([func.FuncOp("transpose_example", ([], [t_out]), Region([block]))])
printer.print_op(module)


# ── Example 3: matmul ─────────────────────────────────────────────

print("\n" + "=" * 54)
print("  Example 3 — matmul: tensor<2x3> @ tensor<3x2> → tensor<2x2>")
print("=" * 54)
print("  A (2x3): [[1,2,3],[4,5,6]]")
print("  B (3x2): [[7,8],[9,10],[11,12]]")
print(SEP)

t_mm = TensorType(f32, [2, 2])
ops_a2, a2 = make_tensor_2d([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3)
ops_b2, b2 = make_tensor_2d([7.0, 8.0, 9.0, 10.0, 11.0, 12.0], 3, 2)
mm  = TensorMatmulOp(a2, b2, t_mm)
ret = func.ReturnOp(mm.results[0])

block  = Block(ops_a2 + ops_b2 + [mm, ret])
module = ModuleOp([func.FuncOp("matmul_example", ([], [t_mm]), Region([block]))])
printer.print_op(module)


# ── Example 4: ML forward pass ────────────────────────────────────

print("\n" + "=" * 54)
print("  Example 4 — ML forward pass: mul(input,weight) → relu → add(bias)")
print("=" * 54)
print("  input  : [ 2.0, -1.0,  3.0, -2.0]")
print("  weight : [ 1.0,  1.0,  1.0,  1.0]")
print("  bias   : [ 0.5,  0.5,  0.5,  0.5]")
print("  ops    : mul → relu → add")
print(SEP)

ops_inp,    inp    = make_tensor_1d([2.0, -1.0,  3.0, -2.0])
ops_weight, weight = make_tensor_1d([1.0,  1.0,  1.0,  1.0])
ops_bias,   bias   = make_tensor_1d([0.5,  0.5,  0.5,  0.5])

mul  = TensorMulOp(inp, weight)
relu2 = TensorReluOp(mul.results[0])
add2  = TensorAddOp(relu2.results[0], bias)
ret   = func.ReturnOp(add2.results[0])

block  = Block(ops_inp + ops_weight + ops_bias + [mul, relu2, add2, ret])
module = ModuleOp([func.FuncOp("forward_pass", ([], [t4]), Region([block]))])
printer.print_op(module)

print()
