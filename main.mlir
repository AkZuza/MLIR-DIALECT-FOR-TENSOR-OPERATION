// main.mlir
// ---------
// Source program written in the custom tensor_ops dialect.
// Edit this file to change what gets compiled.
//
// Current program: single neuron forward pass
//   relu(input * weight) + bias
//   = relu(2.0 * 1.5) + 0.5
//   = relu(3.0) + 0.5
//   = 3.5
//
// Supported ops:
//   "tensor_ops.add"      (f32, f32) -> f32
//   "tensor_ops.sub"      (f32, f32) -> f32
//   "tensor_ops.mul"      (f32, f32) -> f32
//   "tensor_ops.div"      (f32, f32) -> f32
//   "tensor_ops.relu"     (f32) -> f32
//   "tensor_ops.sigmoid"  (f32) -> f32
//
// The function must be named @forward and return f32.

builtin.module {
  func.func @forward() -> f32 {
    %inp    = arith.constant 2.000000e+00 : f32
    %weight = arith.constant 1.500000e+00 : f32
    %bias   = arith.constant 5.000000e-01 : f32
    %mul    = "tensor_ops.mul"(%inp, %weight) : (f32, f32) -> f32
    %act    = "tensor_ops.relu"(%mul) : (f32) -> f32
    %out    = "tensor_ops.add"(%act, %bias) : (f32, f32) -> f32
    func.return %out : f32
  }
}
