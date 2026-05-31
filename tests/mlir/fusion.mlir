// fusion.mlir
// Op fusion: tensor_ops.add immediately followed by tensor_ops.relu,
// where the add result has exactly one use, merges into tensor_ops.add_relu.
//
// Before:  tensor_ops.add -> tensor_ops.relu  (2 ops)
// After:   tensor_ops.add_relu                (1 fused op)

builtin.module {
  func.func @fusion_demo() -> f32 {
    %a   = arith.constant 3.000000e+00 : f32
    %b   = arith.constant 4.000000e+00 : f32
    %sum = "tensor_ops.add"(%a, %b) : (f32, f32) -> f32
    %r   = "tensor_ops.relu"(%sum) : (f32) -> f32
    func.return %r : f32
  }
}
