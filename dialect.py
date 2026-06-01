"""
dialect.py
----------
Custom 'tensor_ops' MLIR dialect definition.

Operations
----------
Binary ops  (two f32 inputs → one f32 result):
  tensor_ops.add      element-wise addition          a + b
  tensor_ops.sub      element-wise subtraction       a - b
  tensor_ops.mul      element-wise multiplication    a * b
  tensor_ops.div      element-wise division          a / b

Unary ops   (one f32 input → one f32 result):
  tensor_ops.relu     rectified linear unit          max(x, 0)
  tensor_ops.sigmoid  logistic activation            1 / (1 + exp(-x))

Shape ops   (2-D tensor inputs):
  tensor_ops.transpose  flip axes of a 2-D tensor   MxN -> NxM
  tensor_ops.matmul     matrix multiplication        MxK @ KxN -> MxN

Fused ops   (produced by the op-fusion pass):
  tensor_ops.add_relu   fused add + relu             max(a + b, 0)

All ops accept both scalar f32 and tensor<...xf32> operands.
The result type always matches the left-hand operand type.
"""

from xdsl.irdl import irdl_op_definition, IRDLOperation, operand_def, result_def
from xdsl.ir import Dialect, SSAValue
from xdsl.dialects.builtin import TensorType


# ── Binary Ops ───────────────────────────────────────────────────────────────

@irdl_op_definition
class TensorAddOp(IRDLOperation):
    """
    Element-wise addition: result = lhs + rhs

    Both operands must have the same type (scalar f32 or tensor<...xf32>).
    The result type equals the operand type.

    MLIR syntax:
        %out = "tensor_ops.add"(%lhs, %rhs) : (f32, f32) -> f32
    Lowers to:
        arith.addf
    """
    name = "tensor_ops.add"
    lhs = operand_def()
    rhs = operand_def()
    res = result_def()

    def __init__(self, lhs: SSAValue, rhs: SSAValue):
        super().__init__(operands=[lhs, rhs], result_types=[lhs.type])


@irdl_op_definition
class TensorSubOp(IRDLOperation):
    """
    Element-wise subtraction: result = lhs - rhs

    Both operands must have the same type (scalar f32 or tensor<...xf32>).
    The result type equals the operand type.

    MLIR syntax:
        %out = "tensor_ops.sub"(%lhs, %rhs) : (f32, f32) -> f32
    Lowers to:
        arith.subf
    """
    name = "tensor_ops.sub"
    lhs = operand_def()
    rhs = operand_def()
    res = result_def()

    def __init__(self, lhs: SSAValue, rhs: SSAValue):
        super().__init__(operands=[lhs, rhs], result_types=[lhs.type])


@irdl_op_definition
class TensorMulOp(IRDLOperation):
    """
    Element-wise multiplication: result = lhs * rhs

    Both operands must have the same type (scalar f32 or tensor<...xf32>).
    The result type equals the operand type.

    MLIR syntax:
        %out = "tensor_ops.mul"(%lhs, %rhs) : (f32, f32) -> f32
    Lowers to:
        arith.mulf
    """
    name = "tensor_ops.mul"
    lhs = operand_def()
    rhs = operand_def()
    res = result_def()

    def __init__(self, lhs: SSAValue, rhs: SSAValue):
        super().__init__(operands=[lhs, rhs], result_types=[lhs.type])


@irdl_op_definition
class TensorDivOp(IRDLOperation):
    """
    Element-wise division: result = lhs / rhs

    Both operands must have the same type (scalar f32 or tensor<...xf32>).
    Division by zero produces inf/nan per IEEE 754.
    The result type equals the operand type.

    MLIR syntax:
        %out = "tensor_ops.div"(%lhs, %rhs) : (f32, f32) -> f32
    Lowers to:
        arith.divf
    """
    name = "tensor_ops.div"
    lhs = operand_def()
    rhs = operand_def()
    res = result_def()

    def __init__(self, lhs: SSAValue, rhs: SSAValue):
        super().__init__(operands=[lhs, rhs], result_types=[lhs.type])


# ── Unary Ops ────────────────────────────────────────────────────────────────

@irdl_op_definition
class TensorReluOp(IRDLOperation):
    """
    Rectified Linear Unit activation: result = max(inp, 0)

    Clips negative values to zero, passes positive values unchanged.
    Boundary: relu(0) = 0.

    MLIR syntax:
        %out = "tensor_ops.relu"(%inp) : (f32) -> f32
    Lowers to:
        arith.constant 0.0  +  arith.maximumf(inp, 0.0)
    """
    name = "tensor_ops.relu"
    inp = operand_def()
    res = result_def()

    def __init__(self, inp: SSAValue):
        super().__init__(operands=[inp], result_types=[inp.type])


@irdl_op_definition
class TensorSigmoidOp(IRDLOperation):
    """
    Logistic sigmoid activation: result = 1 / (1 + exp(-inp))

    Output is always in the range (0, 1).
    Key values:
        sigmoid(0)   = 0.5
        sigmoid(+∞) → 1.0
        sigmoid(-∞) → 0.0
    Symmetry property: sigmoid(x) + sigmoid(-x) = 1

    MLIR syntax:
        %out = "tensor_ops.sigmoid"(%inp) : (f32) -> f32
    Lowers to:
        arith.negf  →  math.exp  →  arith.addf(1, exp)  →  arith.divf(1, denom)
    """
    name = "tensor_ops.sigmoid"
    inp = operand_def()
    res = result_def()

    def __init__(self, inp: SSAValue):
        super().__init__(operands=[inp], result_types=[inp.type])


# ── Shape Ops ────────────────────────────────────────────────────────────────

@irdl_op_definition
class TensorTransposeOp(IRDLOperation):
    """
    Transpose a 2-D tensor: tensor<MxNxf32> → tensor<NxMxf32>

    Flips the two axes of a matrix. The result type must be explicitly
    provided as it differs from the input type.

    MLIR syntax:
        %out = "tensor_ops.transpose"(%inp) : (tensor<2x3xf32>) -> tensor<3x2xf32>
    Lowers to:
        linalg.transpose  (with permutation [1, 0])
    """
    name = "tensor_ops.transpose"
    inp = operand_def()
    res = result_def()

    def __init__(self, inp: SSAValue, result_type):
        super().__init__(operands=[inp], result_types=[result_type])


# ── 2D Ops ───────────────────────────────────────────────────────────────────

@irdl_op_definition
class TensorMatmulOp(IRDLOperation):
    """
    Matrix multiplication: tensor<MxKxf32> @ tensor<KxNxf32> → tensor<MxNxf32>

    Inner dimensions must agree (lhs cols == rhs rows).
    The result type must be explicitly provided as it differs from both inputs.

    MLIR syntax:
        %out = "tensor_ops.matmul"(%lhs, %rhs)
                 : (tensor<2x3xf32>, tensor<3x2xf32>) -> tensor<2x2xf32>
    Lowers to:
        linalg.matmul
    """
    name = "tensor_ops.matmul"
    lhs = operand_def()
    rhs = operand_def()
    res = result_def()

    def __init__(self, lhs: SSAValue, rhs: SSAValue, result_type):
        super().__init__(operands=[lhs, rhs], result_types=[result_type])


# ── Fused Ops ────────────────────────────────────────────────────────────────

@irdl_op_definition
class TensorAddReluOp(IRDLOperation):
    """
    Fused add + relu: result = max(lhs + rhs, 0)

    Produced automatically by the op-fusion pass when a tensor_ops.add is
    immediately followed by a tensor_ops.relu with exactly one use of the
    add result. Never written by hand — let the compiler create it.

    MLIR syntax:
        %out = "tensor_ops.add_relu"(%lhs, %rhs) : (f32, f32) -> f32
    Lowers to:
        arith.addf  +  arith.maximumf(result, 0.0)
    """
    name = "tensor_ops.add_relu"
    lhs = operand_def()
    rhs = operand_def()
    res = result_def()

    def __init__(self, lhs: SSAValue, rhs: SSAValue):
        super().__init__(operands=[lhs, rhs], result_types=[lhs.type])


# ── Dialect Registration ──────────────────────────────────────────────────────

class TensorOpsDialect(Dialect):
    """
    The tensor_ops dialect — custom ML operator set.

    Provides 9 operations covering the core operations needed for a simple
    neural-network forward pass:
      - Binary arithmetic : add, sub, mul, div
      - Activations       : relu, sigmoid
      - 2-D ops           : transpose, matmul
      - Fused             : add_relu  (compiler-generated)

    Registered dialects that tensor_ops depends on:
      builtin, arith, func, tensor, math  (all loaded by build_context())
    """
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
