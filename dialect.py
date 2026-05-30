"""
dialect.py
----------
Custom 'tensor_ops' MLIR dialect definition.

Operations:
  Binary ops (two tensor inputs):
    tensor_ops.add      — element-wise addition
    tensor_ops.sub      — element-wise subtraction
    tensor_ops.mul      — element-wise multiplication
    tensor_ops.div      — element-wise division

  Unary ops (one tensor input):
    tensor_ops.relu     — max(x, 0)
    tensor_ops.sigmoid  — 1 / (1 + exp(-x))

  Shape ops:
    tensor_ops.transpose — flip 2D tensor axes (MxN -> NxM)

  2D ops:
    tensor_ops.matmul   — matrix multiplication (MxK @ KxN -> MxN)

  Fused ops (produced by op fusion pass):
    tensor_ops.add_relu — fused add + relu in one op
"""

from xdsl.irdl import irdl_op_definition, IRDLOperation, operand_def, result_def
from xdsl.ir import Dialect, SSAValue
from xdsl.dialects.builtin import TensorType


# ── Binary Ops ───────────────────────────────────────────────────────────────

@irdl_op_definition
class TensorAddOp(IRDLOperation):
    name = "tensor_ops.add"
    lhs = operand_def(); rhs = operand_def(); res = result_def()
    def __init__(self, lhs: SSAValue, rhs: SSAValue):
        super().__init__(operands=[lhs, rhs], result_types=[lhs.type])

@irdl_op_definition
class TensorSubOp(IRDLOperation):
    name = "tensor_ops.sub"
    lhs = operand_def(); rhs = operand_def(); res = result_def()
    def __init__(self, lhs: SSAValue, rhs: SSAValue):
        super().__init__(operands=[lhs, rhs], result_types=[lhs.type])

@irdl_op_definition
class TensorMulOp(IRDLOperation):
    name = "tensor_ops.mul"
    lhs = operand_def(); rhs = operand_def(); res = result_def()
    def __init__(self, lhs: SSAValue, rhs: SSAValue):
        super().__init__(operands=[lhs, rhs], result_types=[lhs.type])

@irdl_op_definition
class TensorDivOp(IRDLOperation):
    name = "tensor_ops.div"
    lhs = operand_def(); rhs = operand_def(); res = result_def()
    def __init__(self, lhs: SSAValue, rhs: SSAValue):
        super().__init__(operands=[lhs, rhs], result_types=[lhs.type])


# ── Unary Ops ────────────────────────────────────────────────────────────────

@irdl_op_definition
class TensorReluOp(IRDLOperation):
    name = "tensor_ops.relu"
    inp = operand_def(); res = result_def()
    def __init__(self, inp: SSAValue):
        super().__init__(operands=[inp], result_types=[inp.type])

@irdl_op_definition
class TensorSigmoidOp(IRDLOperation):
    name = "tensor_ops.sigmoid"
    inp = operand_def(); res = result_def()
    def __init__(self, inp: SSAValue):
        super().__init__(operands=[inp], result_types=[inp.type])


# ── Shape Ops ────────────────────────────────────────────────────────────────

@irdl_op_definition
class TensorTransposeOp(IRDLOperation):
    """Transpose a 2D tensor: tensor<MxNxf32> -> tensor<NxMxf32>"""
    name = "tensor_ops.transpose"
    inp = operand_def(); res = result_def()
    def __init__(self, inp: SSAValue, result_type):
        super().__init__(operands=[inp], result_types=[result_type])


# ── 2D Ops ───────────────────────────────────────────────────────────────────

@irdl_op_definition
class TensorMatmulOp(IRDLOperation):
    """Matrix multiply: tensor<MxKxf32> @ tensor<KxNxf32> -> tensor<MxNxf32>"""
    name = "tensor_ops.matmul"
    lhs = operand_def(); rhs = operand_def(); res = result_def()
    def __init__(self, lhs: SSAValue, rhs: SSAValue, result_type):
        super().__init__(operands=[lhs, rhs], result_types=[result_type])


# ── Fused Ops ────────────────────────────────────────────────────────────────

@irdl_op_definition
class TensorAddReluOp(IRDLOperation):
    """Fused add+relu op — produced by op fusion pass."""
    name = "tensor_ops.add_relu"
    lhs = operand_def(); rhs = operand_def(); res = result_def()
    def __init__(self, lhs: SSAValue, rhs: SSAValue):
        super().__init__(operands=[lhs, rhs], result_types=[lhs.type])


# ── Dialect Registration ──────────────────────────────────────────────────────

class TensorOpsDialect(Dialect):
    name = "tensor_ops"
    operations = [
        TensorAddOp, TensorSubOp, TensorMulOp, TensorDivOp,
        TensorReluOp, TensorSigmoidOp,
        TensorTransposeOp, TensorMatmulOp,
        TensorAddReluOp,
    ]
    attributes = []

    def __init__(self):
        super().__init__(self.name, self.operations, self.attributes)