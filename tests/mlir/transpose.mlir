// transpose.mlir
// Transpose a 2D tensor: tensor<2x3xf32> -> tensor<3x2xf32>
//
// Input (2x3):        Output (3x2):
//   [[1, 2, 3],         [[1, 4],
//    [4, 5, 6]]          [2, 5],
//                        [3, 6]]
//
// After lowering:
//   tensor_ops.transpose -> linalg.transpose

builtin.module {
  func.func @transpose_demo() -> tensor<3x2xf32> {
    %0 = arith.constant 1.000000e+00 : f32
    %1 = arith.constant 2.000000e+00 : f32
    %2 = arith.constant 3.000000e+00 : f32
    %3 = arith.constant 4.000000e+00 : f32
    %4 = arith.constant 5.000000e+00 : f32
    %5 = arith.constant 6.000000e+00 : f32
    %m = tensor.from_elements %0, %1, %2, %3, %4, %5 : tensor<2x3xf32>

    %r = "tensor_ops.transpose"(%m) : (tensor<2x3xf32>) -> tensor<3x2xf32>
    func.return %r : tensor<3x2xf32>
  }
}
