"""
codegen.py
----------
Walk xDSL arith/math scalar f32 ops and emit llvmlite IR.
Then compile to a native object file, link an executable, and run it.

Supported ops (scalar f32 only):
  arith.constant   arith.addf    arith.subf    arith.mulf
  arith.divf       arith.negf    arith.maximumf
  math.exp         func.return

Entry point for tests:
  compile_and_run(module, fn_name) -> float
    Full pipeline: xDSL arith module -> LLVM IR -> object -> exe -> stdout

Class:
  LLVMCodegen
    .codegen_module(module)  - build internal llvmlite Module
    .get_ir()                - return LLVM IR text (.ll format)
    .compile_to_object()     - compile to ELF object bytes
"""

import os
import subprocess
import tempfile

import llvmlite.ir as ll_ir
import llvmlite.binding as ll_binding

from xdsl.dialects.builtin import ModuleOp
from xdsl.dialects import arith as arith_dialect, func, math as math_dialect


ll_binding.initialize_native_target()
ll_binding.initialize_native_asmprinter()

_F32 = ll_ir.FloatType()


class LLVMCodegen:
    """Translate a xDSL arith/math scalar f32 module to llvmlite IR."""

    def __init__(self, module_name: str = "tensor_ops"):
        self.ll_module = ll_ir.Module(name=module_name)
        self.ll_module.triple = ll_binding.get_default_triple()
        self._maxnum_intr = None
        self._exp_intr = None

    # ── Intrinsic declarations ────────────────────────────────────────────────

    def _maxnum(self) -> ll_ir.Function:
        if self._maxnum_intr is None:
            fnty = ll_ir.FunctionType(_F32, [_F32, _F32])
            self._maxnum_intr = self.ll_module.declare_intrinsic(
                "llvm.maxnum", tys=[_F32], fnty=fnty
            )
        return self._maxnum_intr

    def _exp(self) -> ll_ir.Function:
        if self._exp_intr is None:
            self._exp_intr = self.ll_module.declare_intrinsic(
                "llvm.exp", tys=[_F32]
            )
        return self._exp_intr

    # ── Per-op translation ────────────────────────────────────────────────────

    def _translate_op(self, op, builder: ll_ir.IRBuilder, val_map: dict):
        if isinstance(op, arith_dialect.ConstantOp):
            val_map[op.result] = ll_ir.Constant(_F32, op.value.value.data)

        elif isinstance(op, arith_dialect.AddfOp):
            val_map[op.result] = builder.fadd(val_map[op.lhs], val_map[op.rhs])

        elif isinstance(op, arith_dialect.SubfOp):
            val_map[op.result] = builder.fsub(val_map[op.lhs], val_map[op.rhs])

        elif isinstance(op, arith_dialect.MulfOp):
            val_map[op.result] = builder.fmul(val_map[op.lhs], val_map[op.rhs])

        elif isinstance(op, arith_dialect.DivfOp):
            val_map[op.result] = builder.fdiv(val_map[op.lhs], val_map[op.rhs])

        elif isinstance(op, arith_dialect.NegfOp):
            val_map[op.result] = builder.fneg(val_map[op.operand])

        elif isinstance(op, arith_dialect.MaximumfOp):
            val_map[op.result] = builder.call(
                self._maxnum(), [val_map[op.lhs], val_map[op.rhs]]
            )

        elif isinstance(op, math_dialect.ExpOp):
            val_map[op.result] = builder.call(self._exp(), [val_map[op.operand]])

        elif isinstance(op, func.ReturnOp):
            if op.arguments:
                builder.ret(val_map[op.arguments[0]])
            else:
                builder.ret_void()

        # Silently skip ops that don't need codegen (e.g. func.func at module level)

    # ── Function-level codegen ────────────────────────────────────────────────

    def codegen_func(self, fn: func.FuncOp) -> ll_ir.Function:
        ll_fn = ll_ir.Function(
            self.ll_module,
            ll_ir.FunctionType(_F32, []),
            name=fn.sym_name.data,
        )
        block = ll_fn.append_basic_block("entry")
        builder = ll_ir.IRBuilder(block)

        val_map: dict = {}
        for op in fn.body.blocks[0].ops:
            self._translate_op(op, builder, val_map)

        return ll_fn

    def codegen_module(self, module: ModuleOp):
        for op in module.body.blocks[0].ops:
            if isinstance(op, func.FuncOp):
                self.codegen_func(op)

    # ── Output ────────────────────────────────────────────────────────────────

    def get_ir(self) -> str:
        return str(self.ll_module)

    def compile_to_object(self) -> bytes:
        ll_mod = ll_binding.parse_assembly(self.get_ir())
        ll_mod.verify()
        target = ll_binding.Target.from_default_triple()
        tm = target.create_target_machine()
        return tm.emit_object(ll_mod)


# ── Compile + run helper ──────────────────────────────────────────────────────

BUILD_DIR = os.path.join(os.path.dirname(__file__), "build")


def compile_and_run(module: ModuleOp, fn_name: str) -> float:
    """
    Translate module -> LLVM IR -> object file -> link executable -> run.
    Artifacts are saved to build/<fn_name>/:
      out.ll   — LLVM IR text
      out.o    — ELF object file
      main.c   — C main wrapper
      out      — linked executable
    Returns the float printed by the executable.
    """
    cg = LLVMCodegen()
    cg.codegen_module(module)
    obj_bytes = cg.compile_to_object()

    build_fn = os.path.join(BUILD_DIR, fn_name)
    os.makedirs(build_fn, exist_ok=True)

    ll_path  = os.path.join(build_fn, "out.ll")
    obj_path = os.path.join(build_fn, "out.o")
    c_path   = os.path.join(build_fn, "main.c")
    exe_path = os.path.join(build_fn, "out")

    with open(ll_path, "w") as f:
        f.write(cg.get_ir())

    with open(obj_path, "wb") as f:
        f.write(obj_bytes)

    with open(c_path, "w") as f:
        f.write("#include <stdio.h>\n")
        f.write(f"float {fn_name}();\n")
        f.write("int main() {\n")
        f.write(f"    printf(\"%f\\n\", (double){fn_name}());\n")
        f.write("    return 0;\n")
        f.write("}\n")

    subprocess.run(
        ["clang", c_path, obj_path, "-o", exe_path, "-lm"],
        check=True,
        capture_output=True,
    )

    result = subprocess.run(
        [exe_path], capture_output=True, text=True, check=True
    )
    return float(result.stdout.strip())
