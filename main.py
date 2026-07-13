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
  Phase 8 — Compile        clang compiles .ll directly -> ./final.exe
  Phase 9 — Run            execute ./final.exe and print the result

Usage:
    python main.py               (reads main.mlir)
    python main.py other.mlir    (reads a different file)
"""

import sys
import io
import os
import platform
import subprocess
import tempfile

from xdsl.parser import Parser
from xdsl.printer import Printer
from xdsl.dialects import func
from xdsl.dialects.builtin import TensorType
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
    LowerTensorTranspose, LowerTensorMatmul,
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


def get_function(module) -> func.FuncOp:
    for op in module.body.blocks[0].ops:
        if isinstance(op, func.FuncOp):
            return op
    raise ValueError("No func.func found in module")


def print_program_output(lines: list[str]):
    """Unmissable banner around the compiled program's actual output."""
    bar = "*" * W
    print()
    print(f"  {bar}")
    print(f"  *{'PROGRAM OUTPUT'.center(W - 2)}*")
    print(f"  {bar}")
    for ln in lines:
        print(f"  *{(' ' + ln).ljust(W - 2)}*")
    print(f"  {bar}")
    print()


def render_tensor_print(shape: list[int]) -> str:
    """C code that prints the flat `out` buffer, shaped as a vector or matrix."""
    if len(shape) == 1:
        n = shape[0]
        return (
            f"    for (int i = 0; i < {n}; i++) printf(\"%f \", (double)out[i]);\n"
            f"    printf(\"\\n\");\n"
        )
    rows, cols = shape
    return (
        f"    for (int i = 0; i < {rows}; i++) {{\n"
        f"        for (int j = 0; j < {cols}; j++)\n"
        f"            printf(\"%f \", (double)out[i * {cols} + j]);\n"
        f"        printf(\"\\n\");\n"
        f"    }}\n"
    )


def main():
    mlir_file = sys.argv[1] if len(sys.argv) > 1 else "main.mlir"

    if not os.path.exists(mlir_file):
        print(f"Error: '{mlir_file}' not found.")
        print("Create main.mlir with a tensor_ops function and re-run.")
        sys.exit(1)

    IS_WINDOWS = platform.system() == "Windows"
    exe_path   = "./final.exe" if IS_WINDOWS else "./final"

    print(SEP)
    print(f"  tensor_ops Compiler")
    print(f"  Source : {mlir_file}")
    print(f"  Output : {exe_path}")
    print(SEP)

    # ── Phase 1: Parse ────────────────────────────────────────────────────────
    header("Phase 1: Parse  (reading main.mlir)")

    src = open(mlir_file).read()
    ctx = build_context()
    module = Parser(ctx, src).parse_module()

    fn_op   = get_function(module)
    fn_name = fn_op.sym_name.data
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
        LowerTensorTranspose(), LowerTensorMatmul(),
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

    # ── Phase 8: Compile .ll -> exe via clang (Windows-safe, no .o needed) ───
    header("Phase 8: Compile  (.ll -> clang -> " + exe_path + ")")

    out_types  = fn_op.function_type.outputs.data
    is_tensor  = len(out_types) == 1 and isinstance(out_types[0], TensorType)
    out_shape  = list(out_types[0].get_shape()) if is_tensor else []

    with tempfile.TemporaryDirectory() as tmp:
        ll_path = os.path.join(tmp, "out.ll")
        c_path  = os.path.join(tmp, "main.c")

        # Write LLVM IR text file
        with open(ll_path, "w") as f:
            f.write(llvm_ir)

        # Write C main wrapper
        with open(c_path, "w") as f:
            f.write("#include <stdio.h>\n")
            if is_tensor:
                # Tensor results come back through an out-pointer parameter
                # (LLVM has no by-value tensor/array return convention here).
                total = 1
                for d in out_shape:
                    total *= d
                f.write(f"void {fn_name}(float* out);\n")
                f.write("int main() {\n")
                f.write(f"    float out[{total}];\n")
                f.write(f"    {fn_name}(out);\n")
                f.write(render_tensor_print(out_shape))
                f.write("    return 0;\n")
                f.write("}\n")
            else:
                f.write(f"float {fn_name}();\n")
                f.write("int main() {\n")
                f.write(f"    printf(\"%f\\n\", (double){fn_name}());\n")
                f.write("    return 0;\n")
                f.write("}\n")

        # Compile both .ll and .c together — clang handles everything
        cmd = ["clang", ll_path, c_path, "-o", exe_path]
        if not IS_WINDOWS:
            cmd.append("-lm")   # libm for expf (sigmoid)
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            print(f"  [ERROR] clang failed:\n{result.stderr}")
            sys.exit(1)

    print(f"  [OK] Compiled:  {mlir_file}  ->  {exe_path}\n")
    print(f"  LLVM IR  : llvmlite -> .ll text")
    print(f"  Linked with : clang (C main wrapper calls @{fn_name})")
    print(f"  Executable  : {exe_path}")

    # ── Phase 9: Run ──────────────────────────────────────────────────────────
    header("Phase 9: Run  (executing " + exe_path + ")")

    run = subprocess.run([exe_path], capture_output=True, text=True)
    output = run.stdout.strip()
    out_lines = output.splitlines()

    print(f"  $ {exe_path}")
    print_program_output(out_lines)

    if is_tensor:
        print(f"  @{fn_name}() returned tensor<{'x'.join(str(d) for d in out_shape)}xf32>:")
        for ln in out_lines:
            print(f"    {ln}")
    else:
        print(f"  @{fn_name}() returned  {output}")

    print(f"\n{SEP}")
    print(f"  Done.  Edit main.mlir and re-run  python main.py")
    print(f"{SEP}\n")


if __name__ == "__main__":
    main()