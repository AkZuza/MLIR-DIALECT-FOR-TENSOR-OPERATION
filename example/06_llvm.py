"""
example/06_llvm.py
------------------
Demonstrate Phase 8: LLVM backend lowering.

Scalar arith/math ops are lowered to LLVM dialect ops using rewrite patterns.
The resulting MLIR is in LLVM dialect form — the final step before native codegen.

Lowering map:
  arith.constant  ->  llvm.mlir.constant
  arith.addf      ->  llvm.fadd
  arith.subf      ->  llvm.fsub
  arith.mulf      ->  llvm.fmul
  arith.divf      ->  llvm.fdiv
  arith.negf      ->  llvm.fneg
  arith.maximumf  ->  llvm.call_intrinsic "llvm.maxnum.f32"
  math.exp        ->  llvm.call_intrinsic "llvm.exp.f32"
  func.func       ->  llvm.func
  func.return     ->  llvm.return

Run from the project root:
    python example/06_llvm.py
"""
import sys
sys.path.insert(0, ".")

from xdsl.printer import Printer
from llvm_backend import (
    run_llvm_relu_demo,
    run_llvm_sigmoid_demo,
    run_llvm_full_pipeline_demo,
)

printer = Printer(stream=sys.stdout)
SEP  = "-" * 58
SEP2 = "=" * 58

print("\n" + SEP2)
print("  LLVM Backend — arith/math scalar -> LLVM dialect")
print(SEP2)

print("""
  Scalar arith ops lower directly to LLVM dialect ops.
  Tensor ops require bufferization first (not shown here).

  After this pass the IR contains only llvm.* ops and is
  ready for the LLVM backend (e.g. llc for native codegen).
""")

# ── Demo 1: relu(3.0 + 4.0) ──────────────────────────────────────────────────

print("  [1] relu(3.0 + 4.0)")
print(SEP)
run_llvm_relu_demo(printer)

# ── Demo 2: sigmoid(1.5) ──────────────────────────────────────────────────────

print("  [2] sigmoid(1.5) = 1 / (1 + exp(-1.5))")
print(SEP)
run_llvm_sigmoid_demo(printer)

# ── Demo 3: ML scalar step ────────────────────────────────────────────────────

print("  [3] ML scalar step: relu(inp * weight) + bias")
print(SEP)
run_llvm_full_pipeline_demo(printer)

print("  [OK] All arith/math ops converted to LLVM dialect.")
print()
