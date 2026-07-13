"""
parse.py
--------
Reads a restricted C source file, translates it into the tensor_ops MLIR
dialect, then runs the full compiler pipeline to produce a native executable.

Usage:
    python parse.py main.c
    python parse.py example/c/04_matmul.c

Pipeline:
    C source  (main.c)
        │  parse.py — tokenizer + recursive-descent parser
        ▼
    tensor_ops MLIR module   (in-memory)
        │  passes.py — DCE, constant folding, op fusion, lowering
        ▼
    arith / math / linalg MLIR   (no tensor_ops.* ops remain)
        │  codegen.py — llvmlite codegen
        ▼
    LLVM IR  (.ll)
        │  clang → link with generated C main wrapper
        ▼
    ./build/<fn>/out         (native executable)

Supported C subset
------------------
Declarations:
    float x = <expr>;                       scalar
    float v[N] = {1, 2, ...};               1-D matrix (vector)
    float A[R][C] = {{...}, {...}};         2-D matrix
    float B[R][C] = <matrix expr>;          matrix from an expression
    x = <expr>;                             reassignment
    return <expr>;                          scalar or matrix return

Expressions (full precedence, parentheses, unary minus):
    a + b    a - b    a * b    a / b        infix arithmetic
    (a + b) * c                             grouping
    -x                                      negation
    2.5, 1e-3, .5                           inline literals
    relu(e)      sigmoid(e)                 activations (scalar or matrix)
    matmul(A, B)                            (RxK) @ (KxC) -> (RxC)
    transpose(A)                            (RxC) -> (CxR)
    add(a,b) sub(a,b) mul(a,b) div(a,b)     legacy call forms

Matrix semantics:
    - +, -, *, / on two matrices of the same shape are elementwise.
    - matrix ⊕ scalar broadcasts the scalar (e.g. A * 2.0, relu(A + 1.0)).
    - Initializer elements may be any scalar expression: {{x, x*2}, {0, 1}}.

Rules:
    - The function signature must be  float <name>()  {  ... }
      (statements can span lines freely; ';' terminates statements).
    - // and /* */ comments and #-preprocessor lines are ignored.
    - All variables must be declared before use.
    - Only float scalars and constant-shaped float matrices — no ints,
      pointers, loops, or conditionals.
"""

import re
import sys
import io
import os

from xdsl.printer import Printer
from xdsl.dialects.builtin import ModuleOp, f32, FloatAttr, TensorType
from xdsl.dialects.arith import ConstantOp
from xdsl.dialects.tensor import FromElementsOp
from xdsl.dialects import func
from xdsl.ir import Block, Region
from xdsl.transforms.dead_code_elimination import DeadCodeElimination
from xdsl.pattern_rewriter import GreedyRewritePatternApplier, PatternRewriteWalker

from ir_builder import build_context
from dialect import (
    TensorAddOp, TensorSubOp, TensorMulOp, TensorDivOp,
    TensorReluOp, TensorSigmoidOp,
    TensorTransposeOp, TensorMatmulOp,
)
from passes import (
    ConstantFoldAdd, ConstantFoldSub, ConstantFoldMul, ConstantFoldDiv,
    FuseAddRelu,
    LowerTensorAdd, LowerTensorSub, LowerTensorMul, LowerTensorDiv,
    LowerTensorRelu, LowerTensorSigmoid, LowerTensorAddRelu,
    LowerTensorTranspose, LowerTensorMatmul,
)
from codegen import LLVMCodegen, compile_and_run, compile_and_run_tensor

W   = 64
SEP = "=" * W


# ── Tokenizer ─────────────────────────────────────────────────────────────────

_TOKEN = re.compile(
    r'(?P<num>(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)'
    r'|(?P<ident>[A-Za-z_]\w*)'
    r'|(?P<sym>[-+*/=(){}\[\],;])'
    r'|(?P<ws>\s+)'
    r'|(?P<bad>.)'
)

class Token:
    __slots__ = ("kind", "text", "line")

    def __init__(self, kind: str, text: str, line: int):
        self.kind = kind    # 'num' | 'ident' | one of the symbol characters
        self.text = text
        self.line = line

    def __repr__(self):
        return f"'{self.text}'"


def _strip_comments(src: str) -> str:
    """Remove // and /* */ comments and #-preprocessor lines (keep newlines)."""
    src = re.sub(r'/\*.*?\*/', lambda m: '\n' * m.group(0).count('\n'), src,
                 flags=re.DOTALL)
    src = re.sub(r'//[^\n]*', '', src)
    src = re.sub(r'^\s*#[^\n]*', '', src, flags=re.MULTILINE)
    return src


def _tokenize(src: str) -> list[Token]:
    tokens = []
    line = 1
    for m in _TOKEN.finditer(src):
        text = m.group(0)
        if m.lastgroup == 'ws':
            line += text.count('\n')
            continue
        if m.lastgroup == 'bad':
            raise ValueError(f"line {line}: unexpected character '{text}'")
        kind = m.lastgroup if m.lastgroup in ('num', 'ident') else text
        tokens.append(Token(kind, text, line))
    return tokens


# ── Parser ────────────────────────────────────────────────────────────────────
#
# Every parsed expression is a Val: an SSA value plus its shape.
# shape is None for a scalar f32, or a list of dims for tensor<...xf32>.

class Val:
    __slots__ = ("ssa", "shape")

    def __init__(self, ssa, shape=None):
        self.ssa = ssa
        self.shape = shape      # None -> scalar f32, [n] / [r, c] -> matrix

    @property
    def is_matrix(self) -> bool:
        return self.shape is not None


_UNARY_CALLS  = {"relu": TensorReluOp, "sigmoid": TensorSigmoidOp}
_BINARY_CALLS = {"add": TensorAddOp, "sub": TensorSubOp,
                 "mul": TensorMulOp, "div": TensorDivOp}
_INFIX_OPS    = {"+": TensorAddOp, "-": TensorSubOp,
                 "*": TensorMulOp, "/": TensorDivOp}
_OP_SYMBOL    = {"add": "+", "sub": "-", "mul": "*", "div": "/"}


class CParser:
    """
    Recursive-descent parser for the supported C subset.

    Grammar:
        function  := 'float' IDENT '(' 'void'? ')' '{' statement* '}'
        statement := decl | assign | return
        decl      := 'float' IDENT dims? '=' (expr | braces) ';'
        dims      := '[' NUM ']' ('[' NUM ']')?
        braces    := '{' expr (',' expr)* '}'
                   | '{' braces (',' braces)* '}'
        assign    := IDENT '=' expr ';'
        return    := 'return' expr ';'
        expr      := term  (('+' | '-') term)*
        term      := unary (('*' | '/') unary)*
        unary     := '-' unary | primary
        primary   := NUM | IDENT | IDENT '(' expr (',' expr)* ')' | '(' expr ')'

    Emits tensor_ops / arith ops into self.ops as it evaluates, so the
    resulting op list is already in valid SSA order.
    """

    def __init__(self, tokens: list[Token]):
        self.tokens = tokens
        self.pos = 0
        self.ops: list = []                 # emitted xDSL ops, in order
        self.vars: dict[str, Val] = {}      # C variable name -> Val

    # ── token stream helpers ──────────────────────────────────────────────

    def _peek(self, ahead: int = 0) -> Token | None:
        i = self.pos + ahead
        return self.tokens[i] if i < len(self.tokens) else None

    def _next(self) -> Token:
        tok = self._peek()
        if tok is None:
            raise ValueError("unexpected end of file")
        self.pos += 1
        return tok

    def _expect(self, kind: str, what: str = "") -> Token:
        tok = self._peek()
        if tok is None or tok.kind != kind:
            found = f"'{tok.text}'" if tok else "end of file"
            want  = what or f"'{kind}'"
            line  = f"line {tok.line}: " if tok else ""
            raise ValueError(f"{line}expected {want}, found {found}")
        return self._next()

    def _accept(self, kind: str) -> bool:
        tok = self._peek()
        if tok is not None and tok.kind == kind:
            self.pos += 1
            return True
        return False

    def _error(self, tok: Token | None, msg: str):
        line = f"line {tok.line}: " if tok else ""
        raise ValueError(f"{line}{msg}")

    # ── op emission helpers ───────────────────────────────────────────────

    def _const(self, value: float) -> Val:
        op = ConstantOp(FloatAttr(value, f32), f32)
        self.ops.append(op)
        return Val(op.result)

    def _emit(self, op, shape=None) -> Val:
        self.ops.append(op)
        return Val(op.results[0], shape)

    def _apply_binary(self, op_cls, lhs: Val, rhs: Val, sym: str, tok: Token) -> Val:
        """Emit a binary tensor_ops op with shape checking and broadcast."""
        if lhs.is_matrix and rhs.is_matrix:
            if lhs.shape != rhs.shape:
                self._error(tok, f"shape mismatch for '{sym}': "
                                 f"{lhs.shape} vs {rhs.shape}")
            return self._emit(op_cls(lhs.ssa, rhs.ssa), lhs.shape)
        if lhs.is_matrix:                       # matrix ⊕ scalar: broadcast
            return self._emit(op_cls(lhs.ssa, rhs.ssa), lhs.shape)
        if rhs.is_matrix:                       # scalar ⊕ matrix
            if op_cls in (TensorAddOp, TensorMulOp):    # commutative: swap
                return self._emit(op_cls(rhs.ssa, lhs.ssa), rhs.shape)
            if op_cls is TensorSubOp:                   # s - M  =  (-M) + s
                neg = self._apply_binary(TensorMulOp, rhs, self._const(-1.0),
                                         "*", tok)
                return self._emit(TensorAddOp(neg.ssa, lhs.ssa), neg.shape)
            self._error(tok, "scalar / matrix is not supported "
                             "(only matrix / scalar broadcasts)")
        return self._emit(op_cls(lhs.ssa, rhs.ssa))     # scalar ⊕ scalar

    # ── expressions ───────────────────────────────────────────────────────

    def expr(self) -> Val:
        lhs = self.term()
        while self._peek() is not None and self._peek().kind in ("+", "-"):
            tok = self._next()
            rhs = self.term()
            lhs = self._apply_binary(_INFIX_OPS[tok.kind], lhs, rhs,
                                     tok.kind, tok)
        return lhs

    def term(self) -> Val:
        lhs = self.unary()
        while self._peek() is not None and self._peek().kind in ("*", "/"):
            tok = self._next()
            rhs = self.unary()
            lhs = self._apply_binary(_INFIX_OPS[tok.kind], lhs, rhs,
                                     tok.kind, tok)
        return lhs

    def unary(self) -> Val:
        tok = self._peek()
        if tok is not None and tok.kind == "-":
            self._next()
            nxt = self._peek()
            if nxt is not None and nxt.kind == "num":   # literal: fold now
                self._next()
                return self._const(-float(nxt.text))
            x = self.unary()
            return self._apply_binary(TensorMulOp, x, self._const(-1.0),
                                      "*", tok)
        return self.primary()

    def primary(self) -> Val:
        tok = self._next()

        if tok.kind == "num":
            return self._const(float(tok.text))

        if tok.kind == "(":
            val = self.expr()
            self._expect(")")
            return val

        if tok.kind == "ident":
            nxt = self._peek()
            if nxt is not None and nxt.kind == "(":
                return self._call(tok)
            if tok.text not in self.vars:
                self._error(tok, f"undefined variable '{tok.text}'")
            return self.vars[tok.text]

        self._error(tok, f"unexpected token '{tok.text}' in expression")

    def _call(self, name_tok: Token) -> Val:
        name = name_tok.text
        self._expect("(")
        args = [self.expr()]
        while self._accept(","):
            args.append(self.expr())
        self._expect(")")

        def arity(n: int):
            if len(args) != n:
                self._error(name_tok, f"{name}() takes {n} argument(s), "
                                      f"got {len(args)}")

        if name in _UNARY_CALLS:
            arity(1)
            return self._emit(_UNARY_CALLS[name](args[0].ssa), args[0].shape)

        if name in _BINARY_CALLS:
            arity(2)
            return self._apply_binary(_BINARY_CALLS[name], args[0], args[1],
                                      _OP_SYMBOL[name], name_tok)

        if name == "transpose":
            arity(1)
            a = args[0]
            if not a.is_matrix or len(a.shape) != 2:
                self._error(name_tok, "transpose() needs a 2-D matrix")
            rows, cols = a.shape
            op = TensorTransposeOp(a.ssa, TensorType(f32, [cols, rows]))
            return self._emit(op, [cols, rows])

        if name == "matmul":
            arity(2)
            a, b = args
            if not (a.is_matrix and len(a.shape) == 2
                    and b.is_matrix and len(b.shape) == 2):
                self._error(name_tok, "matmul() needs two 2-D matrices")
            m, k  = a.shape
            k2, n = b.shape
            if k != k2:
                self._error(name_tok, f"matmul() inner dimensions disagree: "
                                      f"({m}x{k}) @ ({k2}x{n})")
            op = TensorMatmulOp(a.ssa, b.ssa, TensorType(f32, [m, n]))
            return self._emit(op, [m, n])

        self._error(name_tok, f"unknown function '{name}()'")

    # ── matrix initializers ───────────────────────────────────────────────

    def _braced_row(self) -> list[Val]:
        """{ expr, expr, ... } — each element is a scalar expression."""
        self._expect("{")
        elems = [self._scalar_element()]
        while self._accept(","):
            elems.append(self._scalar_element())
        self._expect("}")
        return elems

    def _scalar_element(self) -> Val:
        tok = self._peek()
        val = self.expr()
        if val.is_matrix:
            self._error(tok, "matrix initializer elements must be scalars")
        return val

    def _braced_init(self, dims: list[int], name_tok: Token) -> Val:
        """Parse {…} or {{…}, …} and build a tensor of the declared shape."""
        if len(dims) == 1:
            elems = self._braced_row()
            if len(elems) != dims[0]:
                self._error(name_tok, f"'{name_tok.text}[{dims[0]}]' "
                                      f"initialized with {len(elems)} elements")
        else:
            rows, cols = dims
            self._expect("{")
            elems = []
            for r in range(rows):
                row = self._braced_row()
                if len(row) != cols:
                    self._error(name_tok, f"row {r} of '{name_tok.text}' has "
                                          f"{len(row)} elements, expected {cols}")
                elems.extend(row)
                if r < rows - 1:
                    self._expect(",")
            self._expect("}")
        op = FromElementsOp(*[e.ssa for e in elems],
                            result_type=TensorType(f32, dims))
        return self._emit(op, dims)

    # ── statements ────────────────────────────────────────────────────────

    def _dims(self) -> list[int] | None:
        """Parse [N] or [R][C] after a variable name, if present."""
        if self._peek() is None or self._peek().kind != "[":
            return None
        dims = []
        while self._accept("["):
            num = self._expect("num", "array dimension")
            d = float(num.text)
            if d != int(d) or int(d) < 1:
                self._error(num, f"array dimension must be a positive "
                                 f"integer, got '{num.text}'")
            dims.append(int(d))
            self._expect("]")
        if len(dims) > 2:
            self._error(num, "only 1-D and 2-D arrays are supported")
        return dims

    def _check_shape(self, tok: Token, declared: list[int] | None, val: Val):
        want = declared            # None -> scalar
        got  = val.shape
        if want != got:
            def show(s):
                return "float" + "".join(f"[{d}]" for d in s) if s else "float (scalar)"
            self._error(tok, f"'{tok.text}' is declared {show(want)} but the "
                             f"initializer is {show(got)}")

    def statement(self) -> Val | None:
        """Parse one statement. Returns the return Val, or None."""
        tok = self._peek()

        if tok.kind == "ident" and tok.text == "return":
            self._next()
            val = self.expr()
            self._expect(";")
            return val

        if tok.kind == "ident" and tok.text == "float":
            self._next()
            name = self._expect("ident", "variable name")
            if name.text in ("float", "return"):
                self._error(name, f"'{name.text}' cannot be a variable name")
            dims = self._dims()
            self._expect("=", f"'=' after declaration of '{name.text}'")
            if dims is not None and self._peek() is not None \
                    and self._peek().kind == "{":
                val = self._braced_init(dims, name)
            else:
                val = self.expr()
                self._check_shape(name, dims, val)
            self._expect(";")
            self.vars[name.text] = val
            return None

        if tok.kind == "ident":
            name = self._next()
            if name.text not in self.vars:
                self._error(name, f"undefined variable '{name.text}' "
                                  f"(declare it with 'float' first)")
            self._expect("=", f"'=' in assignment to '{name.text}'")
            val = self.expr()
            old = self.vars[name.text]
            if old.shape != val.shape:
                self._error(name, f"cannot assign a value of different shape "
                                  f"to '{name.text}'")
            self._expect(";")
            self.vars[name.text] = val
            return None

        self._error(tok, f"unexpected token '{tok.text}' — expected a "
                         f"declaration, assignment, or return")

    # ── function ──────────────────────────────────────────────────────────

    def function(self) -> tuple[str, Val]:
        """Parse 'float name() { ... }' and return (name, return value)."""
        kw = self._expect("ident", "'float' return type")
        if kw.text != "float":
            self._error(kw, f"function must return float, found '{kw.text}'")
        name = self._expect("ident", "function name")
        self._expect("(")
        void = self._peek()
        if void is not None and void.kind == "ident" and void.text == "void":
            self._next()
        self._expect(")")
        self._expect("{")

        ret: Val | None = None
        while True:
            tok = self._peek()
            if tok is None:
                self._error(None, f"missing '}}' at end of '{name.text}'")
            if tok.kind == "}":
                self._next()
                break
            if ret is not None:
                self._error(tok, "statements after 'return' are unreachable")
            ret = self.statement()

        if ret is None:
            self._error(None, f"function '{name.text}' has no return statement")
        return name.text, ret


# ── Build MLIR module from parsed C ───────────────────────────────────────────

def build_module_from_c(c_path: str) -> tuple[ModuleOp, object, str, list[int] | None]:
    """
    Parse a C source file and return (module, ctx, fn_name, ret_shape).

    ret_shape is None when the function returns a scalar f32, or the
    matrix shape ([n] or [rows, cols]) when it returns tensor<...xf32>.
    The module contains one func.func built from tensor_ops operations.
    """
    with open(c_path) as f:
        src = _strip_comments(f.read())
    parser = CParser(_tokenize(src))
    fn_name, ret = parser.function()

    ret_type = TensorType(f32, ret.shape) if ret.is_matrix else f32
    block  = Block(parser.ops + [func.ReturnOp(ret.ssa)])
    fn     = func.FuncOp(fn_name, ([], [ret_type]), Region([block]))
    module = ModuleOp([fn])
    ctx    = build_context()
    return module, ctx, fn_name, ret.shape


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


def format_result(result, shape) -> list[str]:
    """Render a scalar or a flat row-major matrix as printable lines."""
    if shape is None:
        return [f"{result:.6f}"]
    if len(shape) == 1:
        return ["[ " + "  ".join(f"{v:.6f}" for v in result) + " ]"]
    rows, cols = shape
    return [
        "[ " + "  ".join(f"{result[i * cols + j]:.6f}" for j in range(cols)) + " ]"
        for i in range(rows)
    ]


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
        module, ctx, fn_name, ret_shape = build_module_from_c(c_path)
    except ValueError as e:
        print(f"  [ERROR] {e}")
        sys.exit(1)

    ret_desc = (f"tensor<{'x'.join(str(d) for d in ret_shape)}xf32>"
                if ret_shape else "f32")
    print(f"  Function : @{fn_name}() -> {ret_desc}\n")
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
    header("Phase 6: Lowering  (tensor_ops  →  arith + math + linalg)")

    print("  Before:\n")
    print(_sprint(module))

    _apply(module, [
        LowerTensorAdd(), LowerTensorSub(), LowerTensorMul(), LowerTensorDiv(),
        LowerTensorRelu(), LowerTensorSigmoid(), LowerTensorAddRelu(),
        LowerTensorTranspose(), LowerTensorMatmul(),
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

    if ret_shape is None:
        result = compile_and_run(module, fn_name)
    else:
        result = compile_and_run_tensor(module, fn_name, ret_shape)

    build_path = os.path.join("build", fn_name)
    print(f"  [OK] Artifacts saved to  {build_path}/")
    print(f"       out.ll   LLVM IR text")
    print(f"       main.c   C main wrapper")
    print(f"       out      native executable")

    # ── Phase 9: Run ──────────────────────────────────────────────────────────
    header(f"Phase 9: Run  (executing build/{fn_name}/out)")

    exe = os.path.join(build_path, "out")
    print(f"  $ {exe}")

    lines = format_result(result, ret_shape)
    print_program_output(lines)

    if ret_shape is None:
        print(f"  @{fn_name}() returned  {result}")
    else:
        print(f"  @{fn_name}() returned {ret_desc}:")
        for ln in lines:
            print(f"    {ln}")

    print(f"\n{SEP}")
    print(f"  Done.  Edit {c_path} and re-run  python parse.py {c_path}")
    print(f"{SEP}\n")


if __name__ == "__main__":
    main()
