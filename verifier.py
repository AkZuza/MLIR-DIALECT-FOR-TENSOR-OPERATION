"""
verifier.py
-----------
IR verification and shape mismatch checking.

Demo 1 — Valid IR verification
  Confirms SSA correctness and type consistency.

Demo 2 — Shape mismatch checker
  Catches mismatched tensor shapes at compile time
  e.g. adding tensor<4xf32> + tensor<8xf32> is invalid.
"""

from xdsl.context import Context
from xdsl.dialects.builtin import Builtin, ModuleOp, f32, FloatAttr, TensorType
from xdsl.dialects import arith as arith_dialect, func
from xdsl.dialects.tensor import Tensor as TensorDialect, FromElementsOp
from xdsl.ir import Block, Region
from xdsl.printer import Printer

from dialect import (
    TensorAddOp, TensorReluOp, TensorTransposeOp,
    TensorMatmulOp, TensorOpsDialect
)
from ir_builder import build_context, make_tensor_1d, make_tensor_2d


def check_shape_mismatch(op_name: str, lhs_val, rhs_val) -> str:
    """
    Check if two SSA values have matching tensor shapes.
    Returns 'VALID' or an error string.
    """
    lhs_type = lhs_val.type
    rhs_type = rhs_val.type
    if lhs_type == rhs_type:
        return "VALID"
    return f"SHAPE MISMATCH — {lhs_type} vs {rhs_type}"


def _shape_to_list(ty):
    if hasattr(ty, "get_shape"):
        return list(ty.get_shape())
    if hasattr(ty, "shape"):
        return list(ty.shape)
    return list(ty)


def check_transpose_shape(input_val, output_val) -> str:
    lhs_shape = _shape_to_list(input_val.type)
    rhs_shape = _shape_to_list(output_val.type)
    if len(lhs_shape) != 2 or len(rhs_shape) != 2:
        return f"TRANSPOSE SHAPE INVALID — expected 2D tensors: {input_val.type} -> {output_val.type}"
    if rhs_shape == [lhs_shape[1], lhs_shape[0]]:
        return "VALID"
    return f"TRANSPOSE SHAPE MISMATCH — expected {lhs_shape[1]}x{lhs_shape[0]}, got {rhs_shape}"


def check_matmul_shape(lhs_val, rhs_val, result_val) -> str:
    lhs_shape = _shape_to_list(lhs_val.type)
    rhs_shape = _shape_to_list(rhs_val.type)
    res_shape = _shape_to_list(result_val.type)
    if len(lhs_shape) != 2 or len(rhs_shape) != 2 or len(res_shape) != 2:
        return f"MATMUL SHAPE INVALID — all operands must be 2D tensors"
    if lhs_shape[1] != rhs_shape[0]:
        return f"MATMUL SHAPE MISMATCH — inner dims must agree: {lhs_shape} @ {rhs_shape}"
    expected = [lhs_shape[0], rhs_shape[1]]
    if res_shape == expected:
        return "VALID"
    return f"MATMUL RESULT SHAPE MISMATCH — expected {expected}, got {res_shape}"


def run_verifier_demo(ctx: Context, printer: Printer):
    t = TensorType(f32, [4])
    ops_a, a = make_tensor_1d([1.0, 2.0, 3.0, 4.0])
    ops_b, b = make_tensor_1d([5.0, 6.0, 7.0, 8.0])
    ops_c, c = make_tensor_2d([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3)
    ops_d, d = make_tensor_2d([7.0, 8.0, 9.0, 10.0, 11.0, 12.0], 3, 2)
    add  = TensorAddOp(a, b)
    relu = TensorReluOp(add.results[0])
    tr   = TensorTransposeOp(c, TensorType(f32, [3, 2]))
    mm   = TensorMatmulOp(c, d, TensorType(f32, [2, 2]))
    ret  = func.ReturnOp(relu.results[0])
    all_ops = ops_a + ops_b + ops_c + ops_d + [add, relu, tr, mm, ret]
    block  = Block(all_ops)
    module = ModuleOp([func.FuncOp("verify_demo", ([], [t]), Region([block]))])

    print("  IR to verify:")
    print("  " + "-" * 52)
    printer.print_op(module)
    print()

    try:
        module.verify()
        print("  [PASS] IR verification successful.")
        print("         All SSA values defined before use.")
        print("         All operand types are consistent.")
    except Exception as e:
        print(f"  [FAIL] {e}")
    print()


def run_type_safety_demo(ctx: Context):
    print("  Type Safety Check:")
    print("  " + "-" * 52)

    # Valid: tensor<4xf32> + tensor<4xf32>
    ops_a, a = make_tensor_1d([1.0, 2.0, 3.0, 4.0])
    ops_b, b = make_tensor_1d([5.0, 6.0, 7.0, 8.0])
    r1 = check_shape_mismatch("add", a, b)
    print(f"  tensor<4xf32> + tensor<4xf32>  ->  [{r1}]")

    # Invalid: tensor<4xf32> + tensor<8xf32>
    t8 = TensorType(f32, [8])
    c8 = [__import__('xdsl.dialects.arith', fromlist=['ConstantOp']).ConstantOp(
        FloatAttr(1.0, f32), f32) for _ in range(8)]
    tb8 = FromElementsOp(*[c.result for c in c8], result_type=t8)
    r2 = check_shape_mismatch("add", a, tb8.result)
    print(f"  tensor<4xf32> + tensor<8xf32>  ->  [{r2}]")

    # Invalid: tensor<2x3xf32> + tensor<3x2xf32>
    from xdsl.dialects.arith import ConstantOp
    t23 = TensorType(f32, [2, 3])
    t32 = TensorType(f32, [3, 2])
    c23 = [ConstantOp(FloatAttr(1.0, f32), f32) for _ in range(6)]
    c32 = [ConstantOp(FloatAttr(1.0, f32), f32) for _ in range(6)]
    ta = FromElementsOp(*[c.result for c in c23], result_type=t23)
    tb = FromElementsOp(*[c.result for c in c32], result_type=t32)
    r3 = check_shape_mismatch("add", ta.result, tb.result)
    print(f"  tensor<2x3xf32> + tensor<3x2xf32>  ->  [{r3}]")

    # Valid transpose and matmul shapes
    ops_c, c = make_tensor_2d([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3)
    ops_d, d = make_tensor_2d([7.0, 8.0, 9.0, 10.0, 11.0, 12.0], 3, 2)
    tr = TensorTransposeOp(c, TensorType(f32, [3, 2]))
    mm = TensorMatmulOp(c, d, TensorType(f32, [2, 2]))
    r4 = check_transpose_shape(c, tr.results[0])
    r5 = check_matmul_shape(c, d, mm.results[0])
    print(f"  tensor<2x3xf32> transpose -> tensor<3x2xf32>  ->  [{r4}]")
    print(f"  tensor<2x3xf32> @ tensor<3x2xf32>  ->  [{r5}]")

    # Invalid matmul shape
    bad_rhs = make_tensor_2d([1.0, 2.0, 3.0, 4.0], 2, 2)[1]
    r6 = check_matmul_shape(c, bad_rhs, mm.results[0])
    print(f"  tensor<2x3xf32> @ tensor<2x2xf32>  ->  [{r6}]")

    print()