// sub_mul_div.mlir
// Demonstrates sub, mul, and div on tensor<4xf32>.
//
// a = [10, 20, 30, 40]
// b = [2,  4,  5,  8]
// sub(a, b) = [8, 16, 25, 32]
// mul(a, b) = [20, 80, 150, 320]
// div(a, b) = [5,  5,  6,  5]

builtin.module {
  func.func @sub_demo() -> tensor<4xf32> {
    %0 = arith.constant 1.000000e+01 : f32
    %1 = arith.constant 2.000000e+01 : f32
    %2 = arith.constant 3.000000e+01 : f32
    %3 = arith.constant 4.000000e+01 : f32
    %a = tensor.from_elements %0, %1, %2, %3 : tensor<4xf32>

    %4 = arith.constant 2.000000e+00 : f32
    %5 = arith.constant 4.000000e+00 : f32
    %6 = arith.constant 5.000000e+00 : f32
    %7 = arith.constant 8.000000e+00 : f32
    %b = tensor.from_elements %4, %5, %6, %7 : tensor<4xf32>

    %r = "tensor_ops.sub"(%a, %b) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    func.return %r : tensor<4xf32>
  }

  func.func @mul_demo() -> tensor<4xf32> {
    %0 = arith.constant 1.000000e+01 : f32
    %1 = arith.constant 2.000000e+01 : f32
    %2 = arith.constant 3.000000e+01 : f32
    %3 = arith.constant 4.000000e+01 : f32
    %a = tensor.from_elements %0, %1, %2, %3 : tensor<4xf32>

    %4 = arith.constant 2.000000e+00 : f32
    %5 = arith.constant 4.000000e+00 : f32
    %6 = arith.constant 5.000000e+00 : f32
    %7 = arith.constant 8.000000e+00 : f32
    %b = tensor.from_elements %4, %5, %6, %7 : tensor<4xf32>

    %r = "tensor_ops.mul"(%a, %b) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    func.return %r : tensor<4xf32>
  }

  func.func @div_demo() -> tensor<4xf32> {
    %0 = arith.constant 1.000000e+01 : f32
    %1 = arith.constant 2.000000e+01 : f32
    %2 = arith.constant 3.000000e+01 : f32
    %3 = arith.constant 4.000000e+01 : f32
    %a = tensor.from_elements %0, %1, %2, %3 : tensor<4xf32>

    %4 = arith.constant 2.000000e+00 : f32
    %5 = arith.constant 4.000000e+00 : f32
    %6 = arith.constant 5.000000e+00 : f32
    %7 = arith.constant 8.000000e+00 : f32
    %b = tensor.from_elements %4, %5, %6, %7 : tensor<4xf32>

    %r = "tensor_ops.div"(%a, %b) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    func.return %r : tensor<4xf32>
  }
}
