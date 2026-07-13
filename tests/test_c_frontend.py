"""
test_c_frontend.py
------------------
End-to-end tests for the C frontend (parse.py): tokenizer, expression
parser, matrix support, shape diagnostics, and compiled execution.

Each test writes a small C program, parses it into a tensor_ops module,
runs the full pass pipeline (DCE, folding, fusion, lowering), compiles
it with clang, executes the binary, and checks the numeric result.

Run:
    python tests/test_c_frontend.py
"""

import io
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from xdsl.printer import Printer
from xdsl.pattern_rewriter import GreedyRewritePatternApplier, PatternRewriteWalker
from xdsl.transforms.dead_code_elimination import DeadCodeElimination

from parse import build_module_from_c
from passes import (
    ConstantFoldAdd, ConstantFoldSub, ConstantFoldMul, ConstantFoldDiv,
    FuseAddRelu,
    LowerTensorAdd, LowerTensorSub, LowerTensorMul, LowerTensorDiv,
    LowerTensorRelu, LowerTensorSigmoid, LowerTensorAddRelu,
    LowerTensorTranspose, LowerTensorMatmul,
)
from codegen import compile_and_run, compile_and_run_tensor


def _compile_c(src: str):
    """C source text -> (result, ret_shape). result is float or list[float]."""
    with tempfile.NamedTemporaryFile("w", suffix=".c", delete=False) as f:
        f.write(src)
        c_path = f.name
    try:
        module, ctx, fn_name, ret_shape = build_module_from_c(c_path)
        module.verify()
        DeadCodeElimination().apply(ctx, module)
        patterns = [
            ConstantFoldAdd(), ConstantFoldSub(),
            ConstantFoldMul(), ConstantFoldDiv(),
            FuseAddRelu(),
            LowerTensorAdd(), LowerTensorSub(), LowerTensorMul(),
            LowerTensorDiv(), LowerTensorRelu(), LowerTensorSigmoid(),
            LowerTensorAddRelu(), LowerTensorTranspose(), LowerTensorMatmul(),
        ]
        walker = PatternRewriteWalker(
            GreedyRewritePatternApplier(patterns, ctx=ctx))
        walker.rewrite_module(module)
        if ret_shape is None:
            return compile_and_run(module, fn_name), None
        return compile_and_run_tensor(module, fn_name, ret_shape), ret_shape
    finally:
        os.unlink(c_path)


def _sprint(module) -> str:
    buf = io.StringIO()
    Printer(stream=buf).print_op(module)
    return buf.getvalue()


def _parse_c(src: str):
    """C source text -> (module, ctx) without running any passes."""
    with tempfile.NamedTemporaryFile("w", suffix=".c", delete=False) as f:
        f.write(src)
        c_path = f.name
    try:
        module, ctx, _, _ = build_module_from_c(c_path)
        return module, ctx
    finally:
        os.unlink(c_path)


def _parse_error(src: str) -> str:
    """C source text -> the ValueError message the parser raises."""
    with tempfile.NamedTemporaryFile("w", suffix=".c", delete=False) as f:
        f.write(src)
        c_path = f.name
    try:
        build_module_from_c(c_path)
    except ValueError as e:
        return str(e)
    finally:
        os.unlink(c_path)
    raise AssertionError("expected the parser to reject this program")


class TestScalarExpressions(unittest.TestCase):

    def test_precedence(self):
        """* binds tighter than +:  2 + 3 * 4 = 14"""
        result, _ = _compile_c("float f() { return 2.0 + 3.0 * 4.0; }")
        self.assertAlmostEqual(result, 14.0, places=5)

    def test_parentheses(self):
        """(2 + 3) * 4 = 20"""
        result, _ = _compile_c("float f() { return (2.0 + 3.0) * 4.0; }")
        self.assertAlmostEqual(result, 20.0, places=5)

    def test_unary_minus_and_division(self):
        """-6 / 4 + 1 = -0.5"""
        result, _ = _compile_c("float f() { return -6.0 / 4.0 + 1.0; }")
        self.assertAlmostEqual(result, -0.5, places=5)

    def test_variables_and_reassignment(self):
        result, _ = _compile_c("""
            float f() {
                float x = 10.0;
                x = x / 4.0;
                float y = -x;
                return y + x * 3.0;   // -2.5 + 7.5 = 5.0
            }
        """)
        self.assertAlmostEqual(result, 5.0, places=5)

    def test_nested_calls_in_expression(self):
        """relu(-3) + sigmoid(0) * 4 = 0 + 2 = 2"""
        result, _ = _compile_c(
            "float f() { return relu(-3.0) + sigmoid(0.0) * 4.0; }")
        self.assertAlmostEqual(result, 2.0, places=5)

    def test_legacy_call_forms(self):
        """add/sub/mul/div calls still work: div(mul(3,4), sub(8,2)) = 2"""
        result, _ = _compile_c("""
            float f() {
                float a = mul(3.0, 4.0);
                float b = sub(8.0, 2.0);
                return div(a, b);
            }
        """)
        self.assertAlmostEqual(result, 2.0, places=5)


class TestMatrices(unittest.TestCase):

    def test_matrix_elementwise_add(self):
        result, shape = _compile_c("""
            float f() {
                float A[2][2] = {{1, 2}, {3, 4}};
                float B[2][2] = {{10, 20}, {30, 40}};
                return A + B;
            }
        """)
        self.assertEqual(shape, [2, 2])
        self.assertEqual(result, [11.0, 22.0, 33.0, 44.0])

    def test_scalar_broadcast(self):
        """Matrix * scalar, scalar + matrix, scalar - matrix."""
        result, _ = _compile_c("""
            float f() {
                float A[1][3] = {{1, 2, 3}};
                float B[1][3] = A * 2.0;      // [2, 4, 6]
                float C[1][3] = 1.0 + B;      // [3, 5, 7]
                return 10.0 - C;              // [7, 5, 3]
            }
        """)
        self.assertEqual(result, [7.0, 5.0, 3.0])

    def test_relu_on_matrix(self):
        result, _ = _compile_c("""
            float f() {
                float A[1][4] = {{-2, -0.5, 0, 3}};
                return relu(A);
            }
        """)
        self.assertEqual(result, [0.0, 0.0, 0.0, 3.0])

    def test_vector_1d(self):
        result, shape = _compile_c("""
            float f() {
                float v[3] = {1, 2, 3};
                return v * v;
            }
        """)
        self.assertEqual(shape, [3])
        self.assertEqual(result, [1.0, 4.0, 9.0])

    def test_matmul(self):
        result, shape = _compile_c("""
            float f() {
                float A[2][3] = {{1, 2, 3}, {4, 5, 6}};
                float B[3][2] = {{7, 8}, {9, 10}, {11, 12}};
                return matmul(A, B);
            }
        """)
        self.assertEqual(shape, [2, 2])
        self.assertEqual(result, [58.0, 64.0, 139.0, 154.0])

    def test_transpose(self):
        result, shape = _compile_c("""
            float f() {
                float A[2][3] = {{1, 2, 3}, {4, 5, 6}};
                return transpose(A);
            }
        """)
        self.assertEqual(shape, [3, 2])
        self.assertEqual(result, [1.0, 4.0, 2.0, 5.0, 3.0, 6.0])

    def test_expression_initializer_elements(self):
        result, _ = _compile_c("""
            float f() {
                float x = 3.0;
                float A[1][3] = {{x, x * 2.0, -x}};
                return A;
            }
        """)
        self.assertEqual(result, [3.0, 6.0, -3.0])

    def test_mlp_forward(self):
        """relu(x@W1 + b1) @ W2 + b2 -> sigmoid = 0.924142"""
        result, shape = _compile_c("""
            float f() {
                float x[1][2]  = {{1, 2}};
                float W1[2][2] = {{0.5, -1.0}, {1.0, 0.5}};
                float b1[1][2] = {{0.1, 0.2}};
                float W2[2][1] = {{1.0}, {-2.0}};
                float b2[1][1] = {{0.3}};
                float hidden[1][2] = relu(matmul(x, W1) + b1);
                return sigmoid(matmul(hidden, W2) + b2);
            }
        """)
        self.assertEqual(shape, [1, 1])
        self.assertAlmostEqual(result[0], 0.924142, places=5)


class TestAllOpsOnMatrices(unittest.TestCase):
    """Every dialect op exercised on matrix operands."""

    def test_matrix_sub_and_div(self):
        result, _ = _compile_c("""
            float f() {
                float A[2][2] = {{10, 20}, {30, 40}};
                float B[2][2] = {{1, 2}, {3, 4}};
                return (A - B) / B;      // [9, 9, 9, 9]
            }
        """)
        self.assertEqual(result, [9.0, 9.0, 9.0, 9.0])

    def test_sigmoid_on_matrix(self):
        result, _ = _compile_c("""
            float f() {
                float A[1][3] = {{0, 100, -100}};
                return sigmoid(A);
            }
        """)
        self.assertAlmostEqual(result[0], 0.5, places=5)
        self.assertAlmostEqual(result[1], 1.0, places=4)
        self.assertAlmostEqual(result[2], 0.0, places=4)

    def test_double_transpose_is_identity(self):
        result, shape = _compile_c("""
            float f() {
                float A[2][3] = {{1, 2, 3}, {4, 5, 6}};
                return transpose(transpose(A));
            }
        """)
        self.assertEqual(shape, [2, 3])
        self.assertEqual(result, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])

    def test_chained_matmul(self):
        """(A @ B) @ C with three different shapes."""
        result, shape = _compile_c("""
            float f() {
                float A[1][2] = {{1, 2}};
                float B[2][3] = {{1, 0, 1}, {0, 1, 1}};
                float C[3][1] = {{1}, {1}, {1}};
                return matmul(matmul(A, B), C);
                // A@B = [1, 2, 3];  @C = [6]
            }
        """)
        self.assertEqual(shape, [1, 1])
        self.assertEqual(result, [6.0])

    def test_negated_matrix(self):
        result, _ = _compile_c("""
            float f() {
                float A[1][3] = {{1, -2, 3}};
                return -A;
            }
        """)
        self.assertEqual(result, [-1.0, 2.0, -3.0])

    def test_mixed_matrix_scalar_expression(self):
        """Matrices and scalars interleaved in one expression."""
        result, _ = _compile_c("""
            float f() {
                float s = 2.0;
                float A[1][2] = {{3, 4}};
                float B[1][2] = {{1, 1}};
                return (A + B) * s - 4.0 / s;   // [8-2, 10-2] = [6, 8]
            }
        """)
        self.assertEqual(result, [6.0, 8.0])


class TestOptimizationPasses(unittest.TestCase):
    """The optimizer passes fire on C-frontend programs."""

    def test_dce_removes_dead_declaration(self):
        module, ctx = _parse_c("""
            float f() {
                float dead = 42.0;
                float live = 1.0;
                return live;
            }
        """)
        self.assertIn("4.2", _sprint(module))
        DeadCodeElimination().apply(ctx, module)
        after = _sprint(module)
        self.assertNotIn("4.2", after)

    def test_constant_folding_scalar_expression(self):
        module, ctx = _parse_c("float f() { return 2.0 * 3.0 + 4.0; }")
        _apply = PatternRewriteWalker(GreedyRewritePatternApplier(
            [ConstantFoldAdd(), ConstantFoldMul()], ctx=ctx))
        _apply.rewrite_module(module)
        DeadCodeElimination().apply(ctx, module)
        after = _sprint(module)
        # 2*3+4 collapses to a single arith.constant 10.0 — no ops left to run
        self.assertNotIn("tensor_ops.", after)
        self.assertIn("1.000000e+01", after)

    def test_fusion_creates_add_relu_for_matrices(self):
        module, ctx = _parse_c("""
            float f() {
                float A[1][2] = {{1, -5}};
                float B[1][2] = {{1, 1}};
                return relu(A + B);
            }
        """)
        walker = PatternRewriteWalker(GreedyRewritePatternApplier(
            [FuseAddRelu()], ctx=ctx))
        walker.rewrite_module(module)
        after = _sprint(module)
        self.assertIn("tensor_ops.add_relu", after)
        self.assertNotIn("tensor_ops.relu", after.replace("add_relu", ""))


class TestExamplePrograms(unittest.TestCase):
    """Every shipped example compiles, runs, and prints the documented result."""

    EXAMPLES = {
        "01_neuron.c":             (3.5, None),
        "02_expressions.c":        (6.0, None),
        "03_matrix_elementwise.c": ([15.5, 9.0, 13.5, 182.0], [2, 2]),
        "04_matmul.c":             ([58.0, 64.0, 139.0, 154.0], [2, 2]),
        "05_transpose.c":          ([17.0, 22.0, 27.0,
                                     22.0, 29.0, 36.0,
                                     27.0, 36.0, 45.0], [3, 3]),
        "06_mlp_forward.c":        ([0.924142], [1, 1]),
        "07_vectors.c":            ([1.5, 1.0, 2.5, 1.0], [4]),
        "08_optimizer_passes.c":   ([0.0, 12.0, 27.0], [1, 3]),
    }

    def test_all_examples(self):
        ex_dir = os.path.join(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))), "example", "c")
        for fname, (expected, shape) in self.EXAMPLES.items():
            with self.subTest(example=fname):
                with open(os.path.join(ex_dir, fname)) as f:
                    result, got_shape = _compile_c(f.read())
                self.assertEqual(got_shape, shape)
                if shape is None:
                    self.assertAlmostEqual(result, expected, places=5)
                else:
                    self.assertEqual(len(result), len(expected))
                    for want, got in zip(expected, result):
                        self.assertAlmostEqual(want, got, places=5)
                print(f"\n[PASS] example/c/{fname} -> {result}")


class TestDiagnostics(unittest.TestCase):

    def test_shape_mismatch(self):
        msg = _parse_error("""
            float f() {
                float A[2][2] = {{1, 2}, {3, 4}};
                float B[2][3] = {{1, 2, 3}, {4, 5, 6}};
                return A + B;
            }
        """)
        self.assertIn("shape mismatch", msg)

    def test_bad_matmul_dims(self):
        msg = _parse_error("""
            float f() {
                float A[2][3] = {{1, 2, 3}, {4, 5, 6}};
                return matmul(A, A);
            }
        """)
        self.assertIn("inner dimensions disagree", msg)

    def test_undefined_variable(self):
        msg = _parse_error("float f() { return nope * 2.0; }")
        self.assertIn("undefined variable 'nope'", msg)

    def test_wrong_initializer_count(self):
        msg = _parse_error("float f() { float v[3] = {1, 2}; return v; }")
        self.assertIn("initialized with 2 elements", msg)

    def test_declared_shape_must_match_expression(self):
        msg = _parse_error("""
            float f() {
                float A[2][2] = {{1, 2}, {3, 4}};
                float B[3][3] = transpose(A);
                return B;
            }
        """)
        self.assertIn("declared", msg)

    def test_missing_return(self):
        msg = _parse_error("float f() { float x = 1.0; }")
        self.assertIn("no return statement", msg)

    def test_error_includes_line_number(self):
        msg = _parse_error("float f() {\n\n return nope;\n}")
        self.assertIn("line 3", msg)


class TestSyntaxErrors(unittest.TestCase):
    """Malformed source is rejected with a precise, line-numbered message."""

    def test_missing_semicolon(self):
        msg = _parse_error("float f() { float x = 1.0 }")
        self.assertIn("expected ';'", msg)

    def test_unbalanced_parentheses(self):
        msg = _parse_error("float f() { return (1.0 + 2.0; }")
        self.assertIn("expected ')'", msg)

    def test_missing_closing_brace(self):
        msg = _parse_error("float f() { float x = 1.0; return x;")
        self.assertIn("missing '}'", msg)

    def test_illegal_character(self):
        msg = _parse_error("float f() { return 1.0 @ 2.0; }")
        self.assertIn("unexpected character '@'", msg)

    def test_non_float_return_type(self):
        msg = _parse_error("int f() { return 1.0; }")
        self.assertIn("function must return float, found 'int'", msg)

    def test_keyword_as_variable_name(self):
        msg = _parse_error("float f() { float float = 1.0; return float; }")
        self.assertIn("'float' cannot be a variable name", msg)

    def test_unreachable_code_after_return(self):
        msg = _parse_error("float f() { return 1.0; float y = 2.0; }")
        self.assertIn("unreachable", msg)

    def test_flat_initializer_for_2d_matrix(self):
        """A 2-D matrix needs nested braces, not a flat list."""
        msg = _parse_error(
            "float f() { float A[2][2] = {1, 2, 3, 4}; return A; }")
        self.assertIn("expected '{'", msg)


class TestArrayDeclarationErrors(unittest.TestCase):

    def test_zero_dimension(self):
        msg = _parse_error("float f() { float v[0] = {1.0}; return v; }")
        self.assertIn("array dimension must be a positive integer", msg)

    def test_fractional_dimension(self):
        msg = _parse_error("float f() { float v[2.5] = {1, 2}; return v; }")
        self.assertIn("array dimension must be a positive integer", msg)

    def test_three_dimensional_array(self):
        msg = _parse_error(
            "float f() { float t[2][2][2] = {1.0}; return t; }")
        self.assertIn("only 1-D and 2-D arrays are supported", msg)

    def test_ragged_rows(self):
        msg = _parse_error(
            "float f() { float A[2][2] = {{1, 2}, {3}}; return A; }")
        self.assertIn("row 1 of 'A' has 1 elements, expected 2", msg)

    def test_matrix_element_inside_initializer(self):
        msg = _parse_error("""
            float f() {
                float A[1][1] = {{1}};
                float v[2] = {A, 1};
                return v;
            }
        """)
        self.assertIn("matrix initializer elements must be scalars", msg)

    def test_scalar_initializer_for_matrix_declaration(self):
        msg = _parse_error("float f() { float x[2][2] = 5.0; return x; }")
        self.assertIn("declared float[2][2]", msg)
        self.assertIn("float (scalar)", msg)


class TestCallErrors(unittest.TestCase):

    def test_unknown_function(self):
        msg = _parse_error("float f() { return foo(1.0); }")
        self.assertIn("unknown function 'foo()'", msg)

    def test_wrong_arity_unary(self):
        msg = _parse_error("float f() { return relu(1.0, 2.0); }")
        self.assertIn("relu() takes 1 argument(s), got 2", msg)

    def test_wrong_arity_binary(self):
        msg = _parse_error("""
            float f() {
                float A[1][1] = {{1}};
                return matmul(A);
            }
        """)
        self.assertIn("matmul() takes 2 argument(s), got 1", msg)

    def test_transpose_of_scalar(self):
        msg = _parse_error("float f() { return transpose(1.0); }")
        self.assertIn("transpose() needs a 2-D matrix", msg)

    def test_matmul_of_vectors(self):
        """matmul is 2-D only — 1-D vectors are rejected."""
        msg = _parse_error(
            "float f() { float v[2] = {1, 2}; return matmul(v, v); }")
        self.assertIn("matmul() needs two 2-D matrices", msg)


class TestAssignmentErrors(unittest.TestCase):

    def test_assignment_before_declaration(self):
        msg = _parse_error("float f() { x = 5.0; return x; }")
        self.assertIn("undefined variable 'x'", msg)
        self.assertIn("declare it with 'float' first", msg)

    def test_assignment_changes_shape(self):
        msg = _parse_error("""
            float f() {
                float A[1][1] = {{1}};
                float x = 1.0;
                x = A;
                return x;
            }
        """)
        self.assertIn("cannot assign a value of different shape to 'x'", msg)

    def test_scalar_divided_by_matrix(self):
        msg = _parse_error("""
            float f() {
                float A[2][2] = {{1, 2}, {3, 4}};
                return 1.0 / A;
            }
        """)
        self.assertIn("scalar / matrix is not supported", msg)


if __name__ == "__main__":
    unittest.main(verbosity=2)
