// matmul.mlir
// Matrix multiplication: tensor<2x3xf32> @ tensor<3x2xf32> -> tensor<2x2xf32>
//
// A (2x3):              B (3x2):              Result (2x2):
//   [[1, 2, 3],           [[7,  8],             [[58,  64],
//    [4, 5, 6]]            [9,  10],              [139, 154]]
//                          [11, 12]]
//
// After lowering:
//   tensor_ops.matmul -> linalg.matmul

builtin.module {
  func.func @matmul_demo() -> tensor<2x2xf32> {
    %a0 = arith.constant 1.000000e+00 : f32
    %a1 = arith.constant 2.000000e+00 : f32
    %a2 = arith.constant 3.000000e+00 : f32
    %a3 = arith.constant 4.000000e+00 : f32
    %a4 = arith.constant 5.000000e+00 : f32
    %a5 = arith.constant 6.000000e+00 : f32
    %A  = tensor.from_elements %a0, %a1, %a2, %a3, %a4, %a5 : tensor<2x3xf32>

    %b0 = arith.constant 7.000000e+00 : f32
    %b1 = arith.constant 8.000000e+00 : f32
    %b2 = arith.constant 9.000000e+00 : f32
    %b3 = arith.constant 1.000000e+01 : f32
    %b4 = arith.constant 1.100000e+01 : f32
    %b5 = arith.constant 1.200000e+01 : f32
    %B  = tensor.from_elements %b0, %b1, %b2, %b3, %b4, %b5 : tensor<3x2xf32>

    %r = "tensor_ops.matmul"(%A, %B) : (tensor<2x3xf32>, tensor<3x2xf32>) -> tensor<2x2xf32>
    func.return %r : tensor<2x2xf32>
  }
}
