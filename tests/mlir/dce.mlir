// dce.mlir
// Dead Code Elimination: constants whose results are never used are removed.
//
// The constant 9.9e+01 (99.0) is defined but nothing reads its result.
// After DCE it must not appear in the output.

builtin.module {
  func.func @dce_demo() -> f32 {
    %a    = arith.constant 2.000000e+00 : f32
    %b    = arith.constant 3.000000e+00 : f32
    %dead = arith.constant 9.900000e+01 : f32
    %sum  = arith.addf %a, %b : f32
    func.return %sum : f32
  }
}
