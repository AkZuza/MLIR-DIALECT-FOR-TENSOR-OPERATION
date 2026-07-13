"""
codegen.py
----------
Walk xDSL arith/math scalar f32 ops and emit llvmlite IR.
Then compile via clang (.ll -> exe) and run it.

Supported ops (scalar f32):
  arith.constant   arith.addf    arith.subf    arith.mulf
  arith.divf       arith.negf    arith.maximumf
  math.exp         func.return

Supported ops (tensor<...xf32>, constant-shaped):
  tensor.from_elements   linalg.matmul   linalg.transpose

A tensor is represented in val_map as a flat Python list of scalar
llvmlite values (row-major). All arith/math ops above are applied
elementwise when an operand is a tensor, with scalar-vs-tensor
broadcast (e.g. maximumf(tensor, 0.0) from the relu lowering).
linalg.matmul and linalg.transpose are unrolled at codegen time
(shapes are static, known from the tensor types) into plain scalar
instructions — no bufferization or memrefs are needed since every
element is already a compile-time SSA value.

A function returning tensor<...xf32> is emitted as `void @fn(float* out)`
(the caller supplies the output buffer) instead of `float @fn()`, since
LLVM has no tensor/array-by-value return convention here.

Entry points for tests:
  compile_and_run(module, fn_name) -> float
    Full pipeline for scalar-returning functions: xDSL arith module ->
    LLVM IR -> exe -> stdout.
  compile_and_run_tensor(module, fn_name, shape) -> list[float]
    Same, for functions returning tensor<...xf32>.

Class:
  LLVMCodegen
    .codegen_module(module)  - build internal llvmlite Module
    .get_ir()                - return LLVM IR text (.ll format)
"""

import os
import platform
import subprocess

import llvmlite.ir as ll_ir
import llvmlite.binding as ll_binding

from xdsl.dialects.builtin import ModuleOp, TensorType
from xdsl.dialects import arith as arith_dialect, func, math as math_dialect
from xdsl.dialects.tensor import FromElementsOp
from xdsl.dialects.linalg.ops import (
    MatmulOp as LinalgMatmulOp,
    TransposeOp as LinalgTransposeOp,
)


ll_binding.initialize_native_target()
ll_binding.initialize_native_asmprinter()

_F32 = ll_ir.FloatType()
_IS_WINDOWS = platform.system() == "Windows"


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

    # ── Elementwise helpers ───────────────────────────────────────────────────
    #
    # A scalar value is a single llvmlite value; a tensor value is a flat
    # Python list of them. These helpers apply an instruction elementwise
    # and broadcast a scalar against a tensor (either side), so the same
    # lowered arith/math ops work for both scalars and tensors.

    @staticmethod
    def _unary_ew(fn, x):
        return [fn(e) for e in x] if isinstance(x, list) else fn(x)

    @staticmethod
    def _binary_ew(fn, a, b):
        if isinstance(a, list) and isinstance(b, list):
            return [fn(x, y) for x, y in zip(a, b)]
        if isinstance(a, list):
            return [fn(x, b) for x in a]
        if isinstance(b, list):
            return [fn(a, y) for y in b]
        return fn(a, b)

    # ── Per-op translation ────────────────────────────────────────────────────

    def _translate_op(self, op, builder: ll_ir.IRBuilder, val_map: dict, out_ptr=None):
        if isinstance(op, arith_dialect.ConstantOp):
            val_map[op.result] = ll_ir.Constant(_F32, op.value.value.data)

        elif isinstance(op, arith_dialect.AddfOp):
            val_map[op.result] = self._binary_ew(
                builder.fadd, val_map[op.lhs], val_map[op.rhs])

        elif isinstance(op, arith_dialect.SubfOp):
            val_map[op.result] = self._binary_ew(
                builder.fsub, val_map[op.lhs], val_map[op.rhs])

        elif isinstance(op, arith_dialect.MulfOp):
            val_map[op.result] = self._binary_ew(
                builder.fmul, val_map[op.lhs], val_map[op.rhs])

        elif isinstance(op, arith_dialect.DivfOp):
            val_map[op.result] = self._binary_ew(
                builder.fdiv, val_map[op.lhs], val_map[op.rhs])

        elif isinstance(op, arith_dialect.NegfOp):
            val_map[op.result] = self._unary_ew(builder.fneg, val_map[op.operand])

        elif isinstance(op, arith_dialect.MaximumfOp):
            val_map[op.result] = self._binary_ew(
                lambda x, y: builder.call(self._maxnum(), [x, y]),
                val_map[op.lhs], val_map[op.rhs])

        elif isinstance(op, math_dialect.ExpOp):
            val_map[op.result] = self._unary_ew(
                lambda x: builder.call(self._exp(), [x]), val_map[op.operand])

        elif isinstance(op, FromElementsOp):
            # A tensor is just its flattened (row-major) list of scalar values.
            val_map[op.result] = [val_map[e] for e in op.elements]

        elif isinstance(op, LinalgMatmulOp):
            a, b = op.inputs
            init = op.outputs[0]
            m, k = a.type.get_shape()
            _, n = b.type.get_shape()
            a_vals, b_vals, init_vals = val_map[a], val_map[b], val_map[init]

            result = []
            for i in range(m):
                for j in range(n):
                    acc = init_vals[i * n + j]
                    for kk in range(k):
                        prod = builder.fmul(a_vals[i * k + kk], b_vals[kk * n + j])
                        acc = builder.fadd(acc, prod)
                    result.append(acc)
            val_map[op.res[0]] = result

        elif isinstance(op, LinalgTransposeOp):
            # 2-D transpose, unrolled: out[j][i] = in[i][j]
            inp = op.inputs[0]
            rows, cols = inp.type.get_shape()
            in_vals = val_map[inp]
            val_map[op.res[0]] = [
                in_vals[i * cols + j]
                for j in range(cols)
                for i in range(rows)
            ]

        elif isinstance(op, func.ReturnOp):
            if not op.arguments:
                builder.ret_void()
                return
            val = val_map[op.arguments[0]]
            if isinstance(val, list):
                # Tensor result: store each element through the out-pointer.
                for i, elem in enumerate(val):
                    ptr = builder.gep(
                        out_ptr, [ll_ir.Constant(ll_ir.IntType(32), i)], inbounds=True
                    )
                    builder.store(elem, ptr)
                builder.ret_void()
            else:
                builder.ret(val)

        # Silently skip ops that don't need codegen (e.g. func.func at module level)

    # ── Function-level codegen ────────────────────────────────────────────────

    def codegen_func(self, fn: func.FuncOp) -> ll_ir.Function:
        out_types = fn.function_type.outputs.data
        tensor_return = len(out_types) == 1 and isinstance(out_types[0], TensorType)

        if tensor_return:
            fnty = ll_ir.FunctionType(ll_ir.VoidType(), [ll_ir.PointerType(_F32)])
        else:
            fnty = ll_ir.FunctionType(_F32, [])

        ll_fn = ll_ir.Function(self.ll_module, fnty, name=fn.sym_name.data)

        out_ptr = None
        if tensor_return:
            out_ptr = ll_fn.args[0]
            out_ptr.name = "out"

        block = ll_fn.append_basic_block("entry")
        builder = ll_ir.IRBuilder(block)

        val_map: dict = {}
        for op in fn.body.blocks[0].ops:
            self._translate_op(op, builder, val_map, out_ptr)

        return ll_fn

    def codegen_module(self, module: ModuleOp):
        for op in module.body.blocks[0].ops:
            if isinstance(op, func.FuncOp):
                self.codegen_func(op)

    # ── Output ────────────────────────────────────────────────────────────────

    def get_ir(self) -> str:
        return str(self.ll_module)


# ── Compile + run helper ──────────────────────────────────────────────────────

BUILD_DIR = os.path.join(os.path.dirname(__file__), "build")


def compile_and_run(module: ModuleOp, fn_name: str) -> float:
    """
    Translate module -> LLVM IR (.ll) -> clang -> executable -> run.
    Artifacts are saved to build/<fn_name>/:
      out.ll   — LLVM IR text
      main.c   — C main wrapper
      out(.exe) — linked executable
    Returns the float printed by the executable.
    """
    cg = LLVMCodegen()
    cg.codegen_module(module)

    build_fn = os.path.join(BUILD_DIR, fn_name)
    os.makedirs(build_fn, exist_ok=True)

    ll_path  = os.path.join(build_fn, "out.ll")
    c_path   = os.path.join(build_fn, "main.c")
    exe_name = "out.exe" if _IS_WINDOWS else "out"
    exe_path = os.path.join(build_fn, exe_name)

    # Write LLVM IR text
    with open(ll_path, "w") as f:
        f.write(cg.get_ir())

    # Write C main wrapper
    with open(c_path, "w") as f:
        f.write("#include <stdio.h>\n")
        f.write(f"float {fn_name}();\n")
        f.write("int main() {\n")
        f.write(f"    printf(\"%f\\n\", (double){fn_name}());\n")
        f.write("    return 0;\n")
        f.write("}\n")

    # Compile .ll + .c together — no .o needed, no -lm on Windows
    cmd = ["clang", ll_path, c_path, "-o", exe_path]
    if not _IS_WINDOWS:
        cmd.append("-lm")

    subprocess.run(cmd, check=True, capture_output=True)

    result = subprocess.run(
        [exe_path], capture_output=True, text=True, check=True
    )
    return float(result.stdout.strip())


def compile_and_run_tensor(module: ModuleOp, fn_name: str, shape: list[int]) -> list[float]:
    """
    Same pipeline as compile_and_run, for a function returning tensor<...xf32>.
    The LLVM function takes an output pointer (`void @fn(float* out)`); the C
    wrapper allocates the flat buffer, calls it, and prints one element per
    line. Returns the flattened (row-major) result as a list of floats.
    """
    cg = LLVMCodegen()
    cg.codegen_module(module)

    total = 1
    for d in shape:
        total *= d

    build_fn = os.path.join(BUILD_DIR, fn_name)
    os.makedirs(build_fn, exist_ok=True)

    ll_path  = os.path.join(build_fn, "out.ll")
    c_path   = os.path.join(build_fn, "main.c")
    exe_name = "out.exe" if _IS_WINDOWS else "out"
    exe_path = os.path.join(build_fn, exe_name)

    with open(ll_path, "w") as f:
        f.write(cg.get_ir())

    with open(c_path, "w") as f:
        f.write("#include <stdio.h>\n")
        f.write(f"void {fn_name}(float* out);\n")
        f.write("int main() {\n")
        f.write(f"    float out[{total}];\n")
        f.write(f"    {fn_name}(out);\n")
        f.write(f"    for (int i = 0; i < {total}; i++) printf(\"%f\\n\", (double)out[i]);\n")
        f.write("    return 0;\n")
        f.write("}\n")

    cmd = ["clang", ll_path, c_path, "-o", exe_path]
    if not _IS_WINDOWS:
        cmd.append("-lm")

    subprocess.run(cmd, check=True, capture_output=True)

    result = subprocess.run(
        [exe_path], capture_output=True, text=True, check=True
    )
    return [float(line) for line in result.stdout.strip().splitlines()]