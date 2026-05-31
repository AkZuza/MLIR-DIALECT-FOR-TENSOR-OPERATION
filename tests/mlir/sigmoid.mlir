// sigmoid.mlir
// Apply sigmoid activation: 1 / (1 + exp(-x))
//
// input = [0.0, 1.0, 2.0, -1.0]
// sigmoid(0)  ≈ 0.5
// sigmoid(1)  ≈ 0.731
// sigmoid(2)  ≈ 0.880
// sigmoid(-1) ≈ 0.269
//
// After lowering:
//   tensor_ops.sigmoid -> arith.negf + math.exp + arith.addf + arith.divf

builtin.module {
  func.func @sigmoid_demo() -> tensor<4xf32> {
    %0 = arith.constant 0.000000e+00 : f32
    %1 = arith.constant 1.000000e+00 : f32
    %2 = arith.constant 2.000000e+00 : f32
    %3 = arith.constant -1.000000e+00 : f32
    %x = tensor.from_elements %0, %1, %2, %3 : tensor<4xf32>

    %r = "tensor_ops.sigmoid"(%x) : (tensor<4xf32>) -> tensor<4xf32>
    func.return %r : tensor<4xf32>
  }
}
