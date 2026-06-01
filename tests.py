import sys
import unittest

from xdsl.context import Context
from xdsl.printer import Printer

from dialect import TensorOpsDialect
from ir_builder import build_module
from passes import (
    run_lowering_demo,
    run_dce_demo,
    run_constant_folding_demo,
    run_op_fusion_demo,
)
from verifier import run_verifier_demo, run_type_safety_demo
import main


class TestTensorOpsProject(unittest.TestCase):
    def test_dialect_has_ops(self):
        dialect = TensorOpsDialect()
        self.assertIn('tensor_ops.add', [op.name for op in dialect.operations])
        self.assertIn('tensor_ops.transpose', [op.name for op in dialect.operations])
        self.assertIn('tensor_ops.matmul', [op.name for op in dialect.operations])

    def test_build_module_verifies(self):
        ctx, module = build_module()
        module.verify()

    def test_demo_passes_run(self):
        printer = Printer(stream=sys.stdout)
        ctx = Context()
        run_dce_demo(ctx, printer)
        run_constant_folding_demo(ctx, printer)
        run_op_fusion_demo(ctx, printer)
        run_lowering_demo(ctx, printer)

    def test_verifier_runs(self):
        printer = Printer(stream=sys.stdout)
        ctx = Context()
        run_verifier_demo(ctx, printer)
        run_type_safety_demo(ctx)

    def test_main_pipeline_runs(self):
        import sys
        old_argv = sys.argv
        sys.argv = [sys.argv[0], "main.mlir"]
        try:
            main.main()
        finally:
            sys.argv = old_argv


if __name__ == '__main__':
    unittest.main()
