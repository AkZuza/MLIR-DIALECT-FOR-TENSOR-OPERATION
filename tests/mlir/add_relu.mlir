// add_relu.mlir
// Element-wise add two tensor<4xf32> tensors, then apply relu.
//
// Expected output after lowering:
//   arith.addf replaces tensor_ops.add
//   arith.maximumf replaces tensor_ops.relu

builtin.module {
  func.func @add_relu() -> tensor<4xf32> {
    %0 = arith.constant 1.000000e+00 : f32
    %1 = arith.constant 2.000000e+00 : f32
    %2 = arith.constant 3.000000e+00 : f32
    %3 = arith.constant 4.000000e+00 : f32
    %a = tensor.from_elements %0, %1, %2, %3 : tensor<4xf32>

    %4 = arith.constant 5.000000e+00 : f32
    %5 = arith.constant 6.000000e+00 : f32
    %6 = arith.constant 7.000000e+00 : f32
    %7 = arith.constant 8.000000e+00 : f32
    %b = tensor.from_elements %4, %5, %6, %7 : tensor<4xf32>

    %sum  = "tensor_ops.add"(%a, %b) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    %relu = "tensor_ops.relu"(%sum) : (tensor<4xf32>) -> tensor<4xf32>
    func.return %relu : tensor<4xf32>
  }
}
