"""
main.py
-------
Entry point — Assignment 10: MLIR Dialect for Tensor Operations

Full pipeline:
  Phase 1 — Dialect Registration       (9 ops across 5 dialects)
  Phase 2 — IR Generation              (7 functions, 1D + 2D tensors)
  Phase 3 — IR Verification            (valid IR + shape mismatch catching)
  Phase 4 — Dead Code Elimination      (removes unused ops)
  Phase 5 — Constant Folding           (compile-time evaluation)
  Phase 6 — Op Fusion                  (add + relu -> add_relu)
  Phase 7 — Lowering Pass              (tensor_ops -> arith + math)
"""

from xdsl.printer import Printer
import sys

from ir_builder import build_module, build_context
from passes import (
    run_dce_demo, run_constant_folding_demo,
    run_op_fusion_demo, run_lowering_demo
)
from verifier import run_verifier_demo, run_type_safety_demo

W = 62

def header(title: str):
    print(f"\n{'=' * W}")
    print(f"  {title}")
    print(f"{'=' * W}\n")


def main():
    printer = Printer(stream=sys.stdout)

    print("=" * W)
    print("   Assignment 10: MLIR Dialect for Tensor Operations")
    print("=" * W)
    print("   Dialect   : tensor_ops")
    print("   Ops       : add, sub, mul, div, relu, sigmoid,")
    print("               transpose, matmul, add_relu (fused)")
    print("   Tensors   : tensor<4xf32>  tensor<2x3xf32>  tensor<3x2xf32>")
    print("   Passes    : DCE, Constant Folding, Op Fusion, Lowering")

    # ── Phase 1 ───────────────────────────────────────────────
    header("Phase 1: Dialect Registration")
    ctx, module = build_module()
    print("  Loaded dialects:")
    print("    builtin     — f32, i32, TensorType, ModuleOp")
    print("    arith       — constant, addf, subf, mulf, divf, negf, maximumf")
    print("    func        — function definition and return")
    print("    tensor      — from_elements (tensor construction)")
    print("    math        — exp (used in sigmoid lowering)")
    print("    tensor_ops  — CUSTOM dialect [our dialect]:")
    print("                  add, sub, mul, div       (binary)")
    print("                  relu, sigmoid            (unary/activation)")
    print("                  transpose, matmul        (2D shape ops)")
    print("                  add_relu                 (fused)")
    print("\n  [OK] All dialects registered successfully.")

    # ── Phase 2 ───────────────────────────────────────────────
    header("Phase 2: IR Generation — All Ops + 1D/2D Tensors")
    printer.print_op(module)
    print()
    print("  IR Notes:")
    print("    tensor.from_elements  — builds tensor from scalar constants")
    print("    tensor<4xf32>         — 1D tensor (4 floats)")
    print("    tensor<2x3xf32>       — 2D tensor (2 rows, 3 cols)")
    print("    tensor<3x2xf32>       — transposed result shape")
    print("    tensor<2x2xf32>       — matmul output shape")
    print("    full_pipeline_demo    — mul(input,weight)->relu->add(bias)")

    # ── Phase 3 ───────────────────────────────────────────────
    header("Phase 3: IR Verification + Shape Mismatch Checker")
    ctx2 = build_context()
    run_verifier_demo(ctx2, printer)
    run_type_safety_demo(ctx2)

    # ── Phase 4 ───────────────────────────────────────────────
    header("Phase 4: Optimization — Dead Code Elimination (DCE)")
    print("  Unused ops (results never read) are removed automatically.\n")
    ctx3 = build_context()
    run_dce_demo(ctx3, printer)

    # ── Phase 5 ───────────────────────────────────────────────
    header("Phase 5: Optimization — Constant Folding")
    print("  When both inputs are compile-time constants,")
    print("  the op is replaced with its pre-computed result.\n")
    print("    tensor_ops.add(3.0, 4.0)  =>  arith.constant 7.0")
    print("    tensor_ops.mul(6.0, 2.0)  =>  arith.constant 12.0\n")
    ctx4 = build_context()
    run_constant_folding_demo(ctx4, printer)

    # ── Phase 6 ───────────────────────────────────────────────
    header("Phase 6: Optimization — Op Fusion (add + relu -> add_relu)")
    print("  When tensor_ops.add is immediately followed by tensor_ops.relu")
    print("  and the add result has only one use, they are fused into")
    print("  a single tensor_ops.add_relu op — fewer ops, faster execution.\n")
    ctx5 = build_context()
    run_op_fusion_demo(ctx5, printer)

    # ── Phase 7 ───────────────────────────────────────────────
    header("Phase 7: Lowering Pass — tensor_ops -> arith + math")
    print("  Converts our high-level dialect down to standard MLIR:")
    print("    tensor_ops.add       ->  arith.addf")
    print("    tensor_ops.sub       ->  arith.subf")
    print("    tensor_ops.mul       ->  arith.mulf")
    print("    tensor_ops.div       ->  arith.divf")
    print("    tensor_ops.relu      ->  arith.constant(0.0) + arith.maximumf")
    print("    tensor_ops.sigmoid   ->  arith.negf + math.exp + arith.addf + arith.divf")
    print("    tensor_ops.transpose ->  tensor.transpose")
    print("    tensor_ops.matmul    ->  tensor.matmul")
    print("    tensor_ops.add_relu  ->  arith.addf + arith.maximumf (fused)\n")
    ctx6 = build_context()
    run_lowering_demo(ctx6, printer)

    # ── Summary ───────────────────────────────────────────────
    header("Summary")
    print("  Custom dialect 'tensor_ops' — 9 operations:")
    print("    Binary : add, sub, mul, div")
    print("    Unary  : relu, sigmoid")
    print("    2D     : transpose, matmul")
    print("    Fused  : add_relu")
    print()
    print("  7 IR functions built:")
    print("    tensor_add_relu_demo    tensor_sub_mul_demo")
    print("    tensor_div_demo         tensor_sigmoid_demo")
    print("    tensor_transpose_demo   tensor_matmul_demo")
    print("    full_pipeline_demo      (ML forward pass)")
    print()
    print("  4 passes demonstrated:")
    print("    Dead Code Elimination   — removes unused ops")
    print("    Constant Folding        — compile-time evaluation")
    print("    Op Fusion               — add+relu -> add_relu")
    print("    Lowering                — tensor_ops -> arith+math")
    print()
    print("  Pipeline:")
    print("    IR Build -> Verify -> DCE -> Fold -> Fuse -> Lower -> arith")
    print(f"\n{'=' * W}\n")


if __name__ == "__main__":
    main()