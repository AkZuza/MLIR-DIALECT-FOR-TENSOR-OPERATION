"""
main.py
-------
Reads main.mlir, runs the full compiler pipeline, and produces ./final.

Pipeline:
  Phase 1 — Parse          read main.mlir, build MLIR module
  Phase 2 — Verify         SSA correctness + type checking
  Phase 3 — DCE            remove unused operations
  Phase 4 — Constant Fold  evaluate compile-time constants
  Phase 5 — Op Fusion      merge add + relu -> add_relu
  Phase 6 — Lowering       tensor_ops.* -> arith.* / math.*
  Phase 7 — LLVM IR        emit llvmlite LLVM IR (.ll format)
  Phase 8 — Compile        llvmlite -> object file, clang -> ./final
  Phase 9 — Run            execute ./final and print the result

Usage:
    python main.py               (reads main.mlir)
    python main.py other.mlir    (reads a different file)
"""

import sys
import io
import os
import subprocess
import tempfile

from xdsl.parser import Parser
from xdsl.printer import Printer
from xdsl.dialects import func
from xdsl.transforms.dead_code_elimination import DeadCodeElimination
from xdsl.pattern_rewriter import GreedyRewritePatternApplier, PatternRewriteWalker

import llvmlite.binding as ll_binding
import llvmlite.ir as ll_ir

from ir_builder import build_context
from passes import (
    ConstantFoldAdd, ConstantFoldSub, ConstantFoldMul, ConstantFoldDiv,
    FuseAddRelu,
    LowerTensorAdd, LowerTensorSub, LowerTensorMul, LowerTensorDiv,
    LowerTensorRelu, LowerTensorSigmoid, LowerTensorAddRelu,
)
from codegen import LLVMCodegen

W   = 64
SEP = "=" * W


def header(title: str):
    print(f"\n{SEP}")
    print(f"  {title}")
    print(f"{SEP}\n")


def sprint(module) -> str:
    buf = io.StringIO()
    Printer(stream=buf).print_op(module)
    return buf.getvalue()


def apply_passes(module, patterns, ctx):
    greedy = GreedyRewritePatternApplier(patterns, ctx=ctx)
    PatternRewriteWalker(greedy).rewrite_module(module)


def get_function_name(module) -> str:
    for op in module.body.blocks[0].ops:
        if isinstance(op, func.FuncOp):
            return op.sym_name.data
    raise ValueError("No func.func found in module")


def main():
    mlir_file = sys.argv[1] if len(sys.argv) > 1 else "main.mlir"

    if not os.path.exists(mlir_file):
        print(f"Error: '{mlir_file}' not found.")
        print("Create main.mlir with a tensor_ops function and re-run.")
        sys.exit(1)

    print(SEP)
    print(f"  tensor_ops Compiler")
    print(f"  Source : {mlir_file}")
    print(f"  Output : ./final")
    print(SEP)

    # ── Phase 1: Parse ────────────────────────────────────────────────────────
    header("Phase 1: Parse  (reading main.mlir)")

    src = open(mlir_file).read()
    ctx = build_context()
    module = Parser(ctx, src).parse_module()

    fn_name = get_function_name(module)
    print(f"  Function : @{fn_name}\n")
    print(sprint(module))

    # ── Phase 2: Verify ───────────────────────────────────────────────────────
    header("Phase 2: Verify  (SSA + type checking)")

    try:
        module.verify()
        print("  [OK] IR is valid — all SSA values defined before use,")
        print("       all operand types are consistent.\n")
    except Exception as e:
        print(f"  [ERROR] Verification failed: {e}")
        sys.exit(1)

    # ── Phase 3: Dead Code Elimination ────────────────────────────────────────
    header("Phase 3: Dead Code Elimination")

    before = sprint(module)
    DeadCodeElimination().apply(ctx, module)
    after = sprint(module)

    if before == after:
        print("  No dead code found — IR unchanged.\n")
    else:
        print("  Removed unused operations:\n")
    print(after)

    # ── Phase 4: Constant Folding ─────────────────────────────────────────────
    header("Phase 4: Constant Folding")

    before = sprint(module)
    apply_passes(module, [
        ConstantFoldAdd(), ConstantFoldSub(),
        ConstantFoldMul(), ConstantFoldDiv(),
    ], ctx)
    DeadCodeElimination().apply(ctx, module)
    after = sprint(module)

    if before == after:
        print("  No constant-foldable ops found — IR unchanged.\n")
    else:
        print("  Compile-time constants evaluated:\n")
    print(after)

    # ── Phase 5: Op Fusion ────────────────────────────────────────────────────
    header("Phase 5: Op Fusion  (add + relu -> add_relu)")

    before = sprint(module)
    apply_passes(module, [FuseAddRelu()], ctx)
    after = sprint(module)

    if before == after:
        print("  No fuseable add+relu pairs found — IR unchanged.\n")
    else:
        print("  Fused add + relu into add_relu:\n")
    print(after)

    # ── Phase 6: Lowering ─────────────────────────────────────────────────────
    header("Phase 6: Lowering  (tensor_ops -> arith + math)")

    print("  Before:\n")
    print(sprint(module))

    apply_passes(module, [
        LowerTensorAdd(), LowerTensorSub(), LowerTensorMul(), LowerTensorDiv(),
        LowerTensorRelu(), LowerTensorSigmoid(), LowerTensorAddRelu(),
    ], ctx)

    lowered = sprint(module)
    print("  After  (no tensor_ops.* remain):\n")
    print(lowered)

    if "tensor_ops." in lowered:
        print("  [ERROR] Some tensor_ops.* ops were not lowered.")
        sys.exit(1)
    print("  [OK] All tensor_ops.* ops eliminated.\n")

    # ── Phase 7: LLVM IR ──────────────────────────────────────────────────────
    header("Phase 7: LLVM IR  (llvmlite codegen)")

    cg = LLVMCodegen()
    cg.codegen_module(module)
    llvm_ir = cg.get_ir()
    print(llvm_ir)

    # ── Phase 8: Compile to ./final ───────────────────────────────────────────
    header("Phase 8: Compile  (object file -> ./final)")

    ll_binding.initialize_native_target()
    ll_binding.initialize_native_asmprinter()

    ll_mod = ll_binding.parse_assembly(llvm_ir)
    ll_mod.verify()
    target = ll_binding.Target.from_default_triple()
    tm     = target.create_target_machine()
    obj_bytes = tm.emit_object(ll_mod)

    exe_path = "./final"
    with tempfile.TemporaryDirectory() as tmp:
        obj_path = os.path.join(tmp, "out.o")
        c_path   = os.path.join(tmp, "main.c")

        with open(obj_path, "wb") as f:
            f.write(obj_bytes)

        with open(c_path, "w") as f:
            f.write("#include <stdio.h>\n")
            f.write(f"float {fn_name}();\n")
            f.write("int main() {\n")
            f.write(f"    printf(\"%f\\n\", (double){fn_name}());\n")
            f.write("    return 0;\n")
            f.write("}\n")

        result = subprocess.run(
            ["clang", c_path, obj_path, "-o", exe_path, "-lm"],
            capture_output=True, text=True,
        )
        if result.returncode != 0:
            print(f"  [ERROR] clang failed:\n{result.stderr}")
            sys.exit(1)

    print(f"  [OK] Compiled:  {mlir_file}  ->  {exe_path}\n")
    print(f"  Object code : llvmlite -> ELF .o ({len(obj_bytes)} bytes)")
    print(f"  Linked with : clang (C main wrapper calls @{fn_name})")
    print(f"  Executable  : {exe_path}")

    # ── Phase 9: Run ──────────────────────────────────────────────────────────
    header("Phase 9: Run  (executing ./final)")

    run = subprocess.run([exe_path], capture_output=True, text=True)
    output = run.stdout.strip()

    print(f"  $ ./final")
    print(f"  {output}\n")
    print(f"  @{fn_name}() returned  {output}")

    print(f"\n{SEP}")
    print(f"  Done.  Edit main.mlir and re-run  python main.py")
    print(f"{SEP}\n")


if __name__ == "__main__":
    main()
