"""
ir_builder.py
-------------
Builds MLIR IR using the custom tensor_ops dialect.

Functions built:
  1. tensor_add_relu_demo    — add + relu on tensor<4xf32>
  2. tensor_sub_mul_demo     — sub + mul on tensor<4xf32>
  3. tensor_div_demo         — division op on tensor<4xf32>
  4. tensor_sigmoid_demo     — sigmoid activation on tensor<4xf32>
  5. tensor_transpose_demo   — transpose tensor<2x3xf32> -> tensor<3x2xf32>
  6. tensor_matmul_demo      — matmul tensor<2x3> @ tensor<3x2> -> tensor<2x2>
  7. full_pipeline_demo      — realistic ML forward pass (mul->relu->add)
"""

from xdsl.context import Context
from xdsl.dialects.builtin import Builtin, ModuleOp, f32, FloatAttr, TensorType
from xdsl.dialects import arith as arith_dialect, func
from xdsl.dialects.arith import ConstantOp
from xdsl.dialects.tensor import Tensor as TensorDialect, FromElementsOp
from xdsl.dialects import math as math_dialect
from xdsl.ir import Block, Region

from dialect import (
    TensorAddOp, TensorSubOp, TensorMulOp, TensorDivOp,
    TensorReluOp, TensorSigmoidOp,
    TensorTransposeOp, TensorMatmulOp,
    TensorAddReluOp, TensorOpsDialect
)


def build_context() -> Context:
    ctx = Context()
    ctx.load_dialect(Builtin)
    ctx.load_dialect(arith_dialect.Arith)
    ctx.load_dialect(func.Func)
    ctx.load_dialect(TensorDialect)
    ctx.load_dialect(math_dialect.Math)
    ctx.load_dialect(TensorOpsDialect)
    return ctx


def make_tensor_1d(elements: list[float]):
    """Create 1D tensor<Nxf32> from a list of floats. Returns (ops, ssa_value)."""
    t_type = TensorType(f32, [len(elements)])
    consts = [ConstantOp(FloatAttr(v, f32), f32) for v in elements]
    from_el = FromElementsOp(*[c.result for c in consts], result_type=t_type)
    return consts + [from_el], from_el.result


def make_tensor_2d(elements: list[float], rows: int, cols: int):
    """Create 2D tensor<RxCxf32> from a flat list. Returns (ops, ssa_value)."""
    t_type = TensorType(f32, [rows, cols])
    consts = [ConstantOp(FloatAttr(v, f32), f32) for v in elements]
    from_el = FromElementsOp(*[c.result for c in consts], result_type=t_type)
    return consts + [from_el], from_el.result


def build_add_relu_function() -> func.FuncOp:
    t = TensorType(f32, [4])
    ops_a, a = make_tensor_1d([1.0, 2.0, 3.0, 4.0])
    ops_b, b = make_tensor_1d([5.0, 6.0, 7.0, 8.0])
    add  = TensorAddOp(a, b)
    relu = TensorReluOp(add.results[0])
    ret  = func.ReturnOp(relu.results[0])
    block = Block(ops_a + ops_b + [add, relu, ret])
    return func.FuncOp("tensor_add_relu_demo", ([], [t]), Region([block]))


def build_sub_mul_function() -> func.FuncOp:
    t = TensorType(f32, [4])
    ops_a, a = make_tensor_1d([10.0, 20.0, 30.0, 40.0])
    ops_b, b = make_tensor_1d([1.0,  2.0,  3.0,  4.0])
    sub = TensorSubOp(a, b)
    mul = TensorMulOp(sub.results[0], b)
    ret = func.ReturnOp(mul.results[0])
    block = Block(ops_a + ops_b + [sub, mul, ret])
    return func.FuncOp("tensor_sub_mul_demo", ([], [t]), Region([block]))


def build_div_function() -> func.FuncOp:
    t = TensorType(f32, [4])
    ops_a, a = make_tensor_1d([10.0, 20.0, 30.0, 40.0])
    ops_b, b = make_tensor_1d([2.0,  4.0,  5.0,  8.0])
    div = TensorDivOp(a, b)
    ret = func.ReturnOp(div.results[0])
    block = Block(ops_a + ops_b + [div, ret])
    return func.FuncOp("tensor_div_demo", ([], [t]), Region([block]))


def build_sigmoid_function() -> func.FuncOp:
    t = TensorType(f32, [4])
    ops_a, a = make_tensor_1d([0.0, 1.0, 2.0, -1.0])
    sig = TensorSigmoidOp(a)
    ret = func.ReturnOp(sig.results[0])
    block = Block(ops_a + [sig, ret])
    return func.FuncOp("tensor_sigmoid_demo", ([], [t]), Region([block]))


def build_transpose_function() -> func.FuncOp:
    t_in  = TensorType(f32, [2, 3])
    t_out = TensorType(f32, [3, 2])
    ops_a, a = make_tensor_2d([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3)
    tr  = TensorTransposeOp(a, t_out)
    ret = func.ReturnOp(tr.results[0])
    block = Block(ops_a + [tr, ret])
    return func.FuncOp("tensor_transpose_demo", ([], [t_out]), Region([block]))


def build_matmul_function() -> func.FuncOp:
    # (2x3) @ (3x2) -> (2x2)
    t_a   = TensorType(f32, [2, 3])
    t_b   = TensorType(f32, [3, 2])
    t_out = TensorType(f32, [2, 2])
    ops_a, a = make_tensor_2d([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3)
    ops_b, b = make_tensor_2d([7.0, 8.0, 9.0, 10.0, 11.0, 12.0], 3, 2)
    mm  = TensorMatmulOp(a, b, t_out)
    ret = func.ReturnOp(mm.results[0])
    block = Block(ops_a + ops_b + [mm, ret])
    return func.FuncOp("tensor_matmul_demo", ([], [t_out]), Region([block]))


def build_full_pipeline_function() -> func.FuncOp:
    """Simulated ML forward pass: mul(input,weight) -> relu -> add(bias)"""
    t = TensorType(f32, [4])
    ops_inp,    inp    = make_tensor_1d([2.0, -1.0,  3.0, -2.0])
    ops_weight, weight = make_tensor_1d([1.0,  1.0,  1.0,  1.0])
    ops_bias,   bias   = make_tensor_1d([0.5,  0.5,  0.5,  0.5])
    mul  = TensorMulOp(inp, weight)
    relu = TensorReluOp(mul.results[0])
    add  = TensorAddOp(relu.results[0], bias)
    ret  = func.ReturnOp(add.results[0])
    block = Block(ops_inp + ops_weight + ops_bias + [mul, relu, add, ret])
    return func.FuncOp("full_pipeline_demo", ([], [t]), Region([block]))


def build_module() -> tuple[Context, ModuleOp]:
    ctx = build_context()
    module = ModuleOp([
        build_add_relu_function(),
        build_sub_mul_function(),
        build_div_function(),
        build_sigmoid_function(),
        build_transpose_function(),
        build_matmul_function(),
        build_full_pipeline_function(),
    ])
    return ctx, module