"""
parse.py
--------
Reads a restricted C source file, translates it into the tensor_ops MLIR
dialect, then runs the full compiler pipeline to produce a native executable.

Usage:
    python parse.py main.c
    python parse.py path/to/other.c

Pipeline:
    C source  (main.c)
        │  parse.py — C parser
        ▼
    tensor_ops MLIR module   (in-memory)
        │  passes.py — DCE, constant folding, op fusion, lowering
        ▼
    arith / math MLIR        (no tensor_ops.* ops remain)
        │  codegen.py — llvmlite codegen
        ▼
    LLVM IR  (.ll)
        │  llvmlite → ELF object, clang → link
        ▼
    ./build/<fn>/out         (native executable)

Supported C subset
------------------
    float <name> = <number>;            arith.constant
    float <name> = add(<a>, <b>);       tensor_ops.add
    float <name> = sub(<a>, <b>);       tensor_ops.sub
    float <name> = mul(<a>, <b>);       tensor_ops.mul
    float <name> = div(<a>, <b>);       tensor_ops.div
    float <name> = relu(<x>);           tensor_ops.relu
    float <name> = sigmoid(<x>);        tensor_ops.sigmoid
    return <name>;

Rules:
    - One statement per line.
    - The function signature must be  float forward() {
    - All variables must be declared before use.
    - Only scalar float (f32) — no arrays, pointers, or other types.
"""

import re
import sys
import io
import os

from xdsl.printer import Printer
from xdsl.dialects.builtin import ModuleOp, f32, FloatAttr
from xdsl.dialects.arith import ConstantOp
from xdsl.dialects import func
from xdsl.ir import Block, Region
from xdsl.transforms.dead_code_elimination import DeadCodeElimination
from xdsl.pattern_rewriter import GreedyRewritePatternApplier, PatternRewriteWalker

from ir_builder import build_context
from dialect import (
    TensorAddOp, TensorSubOp, TensorMulOp, TensorDivOp,
    TensorReluOp, TensorSigmoidOp,
)
from passes import (
    ConstantFoldAdd, ConstantFoldSub, ConstantFoldMul, ConstantFoldDiv,
    FuseAddRelu,
    LowerTensorAdd, LowerTensorSub, LowerTensorMul, LowerTensorDiv,
    LowerTensorRelu, LowerTensorSigmoid, LowerTensorAddRelu,
)
from codegen import LLVMCodegen, compile_and_run

W   = 64
SEP = "=" * W


# ── Regex patterns ────────────────────────────────────────────────────────────

# float x = -3.14;  or  float x = 2.0e+1;
_CONST  = re.compile(
    r'float\s+(\w+)\s*=\s*(-?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s*;'
)
# float x = add(a, b);  sub / mul / div
_BINOP  = re.compile(
    r'float\s+(\w+)\s*=\s*(add|sub|mul|div)\s*\(\s*(\w+)\s*,\s*(\w+)\s*\)\s*;'
)
# float x = relu(a);  or sigmoid(a);
_UNOP   = re.compile(
    r'float\s+(\w+)\s*=\s*(relu|sigmoid)\s*\(\s*(\w+)\s*\)\s*;'
)
# return x;
_RETURN = re.compile(r'return\s+(\w+)\s*;')

# function signature:  float forward() {  or  float my_fn() {
_FUNC_SIG = re.compile(r'float\s+(\w+)\s*\(\s*\)\s*\{')


# ── C source preprocessing ────────────────────────────────────────────────────

def _strip_comments(src: str) -> str:
    """Remove // line comments and /* block comments */ from C source."""
    src = re.sub(r'/\*.*?\*/', '', src, flags=re.DOTALL)
    src = re.sub(r'//[^\n]*', '', src)
    return src


def _extract_function(src: str) -> tuple[str, list[str]]:
    """
    Return (fn_name, body_lines) for the first function in src.
    Raises ValueError if no function is found.
    """
    m = _FUNC_SIG.search(src)
    if not m:
        raise ValueError(
            "No function found. Expected: float <name>() { ... }"
        )
    fn_name = m.group(1)
    body_start = src.index('{', m.start()) + 1

    depth = 1
    i = body_start
    while i < len(src) and depth > 0:
        if src[i] == '{':
            depth += 1
        elif src[i] == '}':
            depth -= 1
        i += 1

    body = src[body_start : i - 1]
    lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
    return fn_name, lines


# ── C body → MLIR ops ─────────────────────────────────────────────────────────

_BINOP_MAP = {
    "add": TensorAddOp,
    "sub": TensorSubOp,
    "mul": TensorMulOp,
    "div": TensorDivOp,
}
_UNOP_MAP = {
    "relu":    TensorReluOp,
    "sigmoid": TensorSigmoidOp,
}


def _parse_body(lines: list[str]) -> tuple[list, object]:
    """
    Translate C body lines into xDSL ops.

    Returns (ops, return_val) where ops is a flat list of Operation objects
    and return_val is the SSAValue to pass to func.return.
    Raises ValueError with a descriptive message on any unsupported line.
    """
    val_map: dict[str, object] = {}   # C variable name → SSAValue
    ops: list = []

    for line in lines:
        # ── constant ─────────────────────────────────────────────────────
        m = _CONST.fullmatch(line)
        if m:
            name, num = m.group(1), float(m.group(2))
            op = ConstantOp(FloatAttr(num, f32), f32)
            ops.append(op)
            val_map[name] = op.result
            continue

        # ── binary op ────────────────────────────────────────────────────
        m = _BINOP.fullmatch(line)
        if m:
            name, fn, a, b = m.group(1), m.group(2), m.group(3), m.group(4)
            _require(a, val_map, line)
            _require(b, val_map, line)
            op = _BINOP_MAP[fn](val_map[a], val_map[b])
            ops.append(op)
            val_map[name] = op.results[0]
            continue

        # ── unary op ─────────────────────────────────────────────────────
        m = _UNOP.fullmatch(line)
        if m:
            name, fn, x = m.group(1), m.group(2), m.group(3)
            _require(x, val_map, line)
            op = _UNOP_MAP[fn](val_map[x])
            ops.append(op)
            val_map[name] = op.results[0]
            continue

        # ── return ────────────────────────────────────────────────────────
        m = _RETURN.fullmatch(line)
        if m:
            name = m.group(1)
            _require(name, val_map, line)
            return ops, val_map[name]

        raise ValueError(f"Unsupported statement: '{line}'")

    raise ValueError("Function body has no return statement.")


def _require(name: str, val_map: dict, line: str):
    if name not in val_map:
        raise ValueError(f"Undefined variable '{name}' in: '{line}'")


# ── Build MLIR module from parsed ops ─────────────────────────────────────────

def build_module_from_c(c_path: str) -> tuple[ModuleOp, object, str]:
    """
    Parse a C source file and return (module, ctx, fn_name).

    The module contains one func.func named after the C function,
    built entirely from tensor_ops dialect operations.
    """
    src = open(c_path).read()
    src = _strip_comments(src)
    fn_name, lines = _extract_function(src)
    body_ops, ret_val = _parse_body(lines)

    ret_op = func.ReturnOp(ret_val)
    block  = Block(body_ops + [ret_op])
    fn     = func.FuncOp(fn_name, ([], [f32]), Region([block]))
    module = ModuleOp([fn])
    ctx    = build_context()
    return module, ctx, fn_name


# ── Pass helpers ──────────────────────────────────────────────────────────────

def _apply(module, patterns, ctx):
    greedy = GreedyRewritePatternApplier(patterns, ctx=ctx)
    PatternRewriteWalker(greedy).rewrite_module(module)


def _sprint(module) -> str:
    buf = io.StringIO()
    Printer(stream=buf).print_op(module)
    return buf.getvalue()


# ── Main pipeline ─────────────────────────────────────────────────────────────

def header(title: str):
    print(f"\n{SEP}")
    print(f"  {title}")
    print(f"{SEP}\n")


def main():
    if len(sys.argv) < 2:
        print("Usage: python parse.py <path-to-c-file>")
        print("Example: python parse.py main.c")
        sys.exit(1)

    c_path = sys.argv[1]
    if not os.path.exists(c_path):
        print(f"Error: '{c_path}' not found.")
        sys.exit(1)

    print(SEP)
    print(f"  tensor_ops Compiler  (C frontend)")
    print(f"  Source : {c_path}")
    print(SEP)

    # ── Phase 1: Parse C → tensor_ops MLIR ───────────────────────────────────
    header("Phase 1: Parse C  →  tensor_ops MLIR")

    try:
        module, ctx, fn_name = build_module_from_c(c_path)
    except ValueError as e:
        print(f"  [ERROR] {e}")
        sys.exit(1)

    print(f"  Function : @{fn_name}\n")
    print(_sprint(module))

    # ── Phase 2: Verify ───────────────────────────────────────────────────────
    header("Phase 2: Verify  (SSA + type checking)")

    try:
        module.verify()
        print("  [OK] IR is valid.\n")
    except Exception as e:
        print(f"  [ERROR] {e}")
        sys.exit(1)

    # ── Phase 3: Dead Code Elimination ────────────────────────────────────────
    header("Phase 3: Dead Code Elimination")

    before = _sprint(module)
    DeadCodeElimination().apply(ctx, module)
    after  = _sprint(module)

    if before == after:
        print("  No dead code found — IR unchanged.\n")
    else:
        print("  Removed unused operations:\n")
    print(after)

    # ── Phase 4: Constant Folding ─────────────────────────────────────────────
    header("Phase 4: Constant Folding")

    before = _sprint(module)
    _apply(module, [
        ConstantFoldAdd(), ConstantFoldSub(),
        ConstantFoldMul(), ConstantFoldDiv(),
    ], ctx)
    DeadCodeElimination().apply(ctx, module)
    after = _sprint(module)

    if before == after:
        print("  No constant-foldable ops — IR unchanged.\n")
    else:
        print("  Compile-time constants evaluated:\n")
    print(after)

    # ── Phase 5: Op Fusion ────────────────────────────────────────────────────
    header("Phase 5: Op Fusion  (add + relu  →  add_relu)")

    before = _sprint(module)
    _apply(module, [FuseAddRelu()], ctx)
    after  = _sprint(module)

    if before == after:
        print("  No fuseable add+relu pairs — IR unchanged.\n")
    else:
        print("  Fused add + relu  →  add_relu:\n")
    print(after)

    # ── Phase 6: Lowering ─────────────────────────────────────────────────────
    header("Phase 6: Lowering  (tensor_ops  →  arith + math)")

    print("  Before:\n")
    print(_sprint(module))

    _apply(module, [
        LowerTensorAdd(), LowerTensorSub(), LowerTensorMul(), LowerTensorDiv(),
        LowerTensorRelu(), LowerTensorSigmoid(), LowerTensorAddRelu(),
    ], ctx)

    after = _sprint(module)
    print("  After  (no tensor_ops.* remain):\n")
    print(after)

    if "tensor_ops." in after:
        print("  [ERROR] Some tensor_ops.* ops were not lowered.")
        sys.exit(1)
    print("  [OK] All tensor_ops.* ops eliminated.\n")

    # ── Phase 7: LLVM IR ──────────────────────────────────────────────────────
    header("Phase 7: LLVM IR  (llvmlite codegen)")

    cg = LLVMCodegen()
    cg.codegen_module(module)
    print(cg.get_ir())

    # ── Phase 8: Compile  →  build/<fn>/out ──────────────────────────────────
    header("Phase 8: Compile  (LLVM IR  →  machine code  →  executable)")

    result = compile_and_run(module, fn_name)

    build_path = os.path.join("build", fn_name)
    print(f"  [OK] Artifacts saved to  {build_path}/")
    print(f"       out.ll   LLVM IR text")
    print(f"       out.o    ELF object file")
    print(f"       main.c   C main wrapper")
    print(f"       out      native executable")

    # ── Phase 9: Run ──────────────────────────────────────────────────────────
    header("Phase 9: Run  (executing build/{fn_name}/out)")

    exe = os.path.join(build_path, "out")
    print(f"  $ {exe}")
    print(f"  {result}\n")
    print(f"  @{fn_name}() returned  {result}")

    print(f"\n{SEP}")
    print(f"  Done.  Edit {c_path} and re-run  python parse.py {c_path}")
    print(f"{SEP}\n")


if __name__ == "__main__":
    main()
