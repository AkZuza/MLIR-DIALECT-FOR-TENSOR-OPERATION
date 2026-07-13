// 08_optimizer_passes.c — watch the optimizer work, phase by phase.
// Run:  python parse.py example/c/08_optimizer_passes.c
//
// This program is written so that each optimization pass has something
// to do. Scroll through the phase logs and you will see:
//
//   Phase 3 (DCE)              'dead' is never used — its constant vanishes.
//   Phase 4 (Constant Fold)    scale = 2.0 * 3.0 becomes a single 6.0.
//   Phase 5 (Op Fusion)        relu(A + ...) becomes one add_relu op.
//   Phase 6 (Lowering)         tensor_ops.* turn into arith/tensor ops.
//
//   B * scale = [6, 12, 18]
//   A + that  = [-3, 12, 27]
//   relu      = [0, 12, 27]
//
// Expected PROGRAM OUTPUT:
//   [ 0.000000  12.000000  27.000000 ]

float forward() {
    float dead  = 42.0;              // removed by dead code elimination
    float scale = 2.0 * 3.0;         // folded to 6.0 at compile time
    float A[1][3] = {{-9, 0, 9}};
    float B[1][3] = {{1, 2, 3}};
    return relu(A + B * scale);      // fused into tensor_ops.add_relu
}
