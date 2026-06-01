// forward_pass.mlir
// Simulated ML forward pass: mul(input, weight) -> relu -> add(bias)
//
// input  = [ 2.0, -1.0,  3.0, -2.0]
// weight = [ 1.0,  1.0,  1.0,  1.0]
// bias   = [ 0.5,  0.5,  0.5,  0.5]
//
// Step 1 — mul:  [ 2.0, -1.0,  3.0, -2.0]
// Step 2 — relu: [ 2.0,  0.0,  3.0,  0.0]   (negatives clamped to 0)
// Step 3 — add:  [ 2.5,  0.5,  3.5,  0.5]   (bias added)

builtin.module {
  func.func @forward_pass() -> tensor<4xf32> {
    %i0 = arith.constant  2.000000e+00 : f32
    %i1 = arith.constant -1.000000e+00 : f32
    %i2 = arith.constant  3.000000e+00 : f32
    %i3 = arith.constant -2.000000e+00 : f32
    %input = tensor.from_elements %i0, %i1, %i2, %i3 : tensor<4xf32>

    %w0 = arith.constant 1.000000e+00 : f32
    %w1 = arith.constant 1.000000e+00 : f32
    %w2 = arith.constant 1.000000e+00 : f32
    %w3 = arith.constant 1.000000e+00 : f32
    %weight = tensor.from_elements %w0, %w1, %w2, %w3 : tensor<4xf32>

    %b0 = arith.constant 5.000000e-01 : f32
    %b1 = arith.constant 5.000000e-01 : f32
    %b2 = arith.constant 5.000000e-01 : f32
    %b3 = arith.constant 5.000000e-01 : f32
    %bias = tensor.from_elements %b0, %b1, %b2, %b3 : tensor<4xf32>

    %scaled = "tensor_ops.mul"(%input, %weight) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    %act    = "tensor_ops.relu"(%scaled) : (tensor<4xf32>) -> tensor<4xf32>
    %out    = "tensor_ops.add"(%act, %bias) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    func.return %out : tensor<4xf32>
  }
}
