// constant_fold.mlir
// Constant folding: when both inputs are compile-time constants,
// the op is replaced with the pre-computed result.
//
//   tensor_ops.add(3.0, 4.0) => arith.constant 7.0
//   tensor_ops.mul(6.0, 2.0) => arith.constant 12.0
//   tensor_ops.sub(10.0, 3.0) => arith.constant 7.0
//   tensor_ops.div(9.0, 3.0) => arith.constant 3.0

builtin.module {
  func.func @fold_add() -> f32 {
    %a = arith.constant 3.000000e+00 : f32
    %b = arith.constant 4.000000e+00 : f32
    %r = "tensor_ops.add"(%a, %b) : (f32, f32) -> f32
    func.return %r : f32
  }

  func.func @fold_mul() -> f32 {
    %a = arith.constant 6.000000e+00 : f32
    %b = arith.constant 2.000000e+00 : f32
    %r = "tensor_ops.mul"(%a, %b) : (f32, f32) -> f32
    func.return %r : f32
  }

  func.func @fold_sub() -> f32 {
    %a = arith.constant 1.000000e+01 : f32
    %b = arith.constant 3.000000e+00 : f32
    %r = "tensor_ops.sub"(%a, %b) : (f32, f32) -> f32
    func.return %r : f32
  }

  func.func @fold_div() -> f32 {
    %a = arith.constant 9.000000e+00 : f32
    %b = arith.constant 3.000000e+00 : f32
    %r = "tensor_ops.div"(%a, %b) : (f32, f32) -> f32
    func.return %r : f32
  }
}
