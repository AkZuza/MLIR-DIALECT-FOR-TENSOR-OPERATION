"""
tests/driver.py
---------------
Parse a tensor_ops .mlir file, run all passes, and print before/after IR.

Usage:
    python tests/driver.py tests/mlir/<file>.mlir [--pass dce|fold|fuse|lower|all]

Examples:
    python tests/driver.py tests/mlir/add_relu.mlir
    python tests/driver.py tests/mlir/constant_fold.mlir --pass fold
    python tests/driver.py tests/mlir/fusion.mlir --pass fuse
    python tests/driver.py tests/mlir/forward_pass.mlir --pass all
    python tests/driver.py tests/mlir/matmul.mlir --pass lower
"""

import sys
import argparse

sys.path.insert(0, ".")

from xdsl.parser import Parser
from xdsl.printer import Printer
from xdsl.pattern_rewriter import GreedyRewritePatternApplier, PatternRewriteWalker
from xdsl.transforms.dead_code_elimination import DeadCodeElimination

from ir_builder import build_context
from passes import (
    ConstantFoldAdd, ConstantFoldSub, ConstantFoldMul, ConstantFoldDiv,
    FuseAddRelu,
    LowerTensorAdd, LowerTensorSub, LowerTensorMul, LowerTensorDiv,
    LowerTensorRelu, LowerTensorSigmoid, LowerTensorTranspose,
    LowerTensorMatmul, LowerTensorAddRelu,
)

SEP  = "-" * 60
SEP2 = "=" * 60


def apply(module, patterns, ctx):
    greedy = GreedyRewritePatternApplier(patterns, ctx=ctx)
    PatternRewriteWalker(greedy).rewrite_module(module)


def run_dce(module, ctx):
    DeadCodeElimination().apply(ctx, module)


def run_fold(module, ctx):
    apply(module, [
        ConstantFoldAdd(), ConstantFoldSub(),
        ConstantFoldMul(), ConstantFoldDiv(),
    ], ctx)
    run_dce(module, ctx)


def run_fuse(module, ctx):
    apply(module, [FuseAddRelu()], ctx)


def run_lower(module, ctx):
    apply(module, [
        LowerTensorAdd(), LowerTensorSub(), LowerTensorMul(), LowerTensorDiv(),
        LowerTensorRelu(), LowerTensorSigmoid(), LowerTensorAddRelu(),
        LowerTensorTranspose(), LowerTensorMatmul(),
    ], ctx)


PASSES = {
    "dce":   ("Dead Code Elimination",  run_dce),
    "fold":  ("Constant Folding",       run_fold),
    "fuse":  ("Op Fusion",              run_fuse),
    "lower": ("Lowering (tensor_ops -> arith + math + linalg)", run_lower),
}


def main():
    parser = argparse.ArgumentParser(description="tensor_ops MLIR driver")
    parser.add_argument("file",   help=".mlir file to compile")
    parser.add_argument("--pass", dest="pass_name", default="all",
                        choices=list(PASSES.keys()) + ["all"],
                        help="which pass(es) to run (default: all)")
    args = parser.parse_args()

    src = open(args.file).read()
    printer = Printer(stream=sys.stdout)

    print(SEP2)
    print(f"  File : {args.file}")
    print(f"  Pass : {args.pass_name}")
    print(SEP2)

    # Parse
    ctx = build_context()
    module = Parser(ctx, src).parse_module()
    module.verify()

    print("\nPARSED IR (input):")
    print(SEP)
    printer.print_op(module)
    print()

    # Run pass(es)
    if args.pass_name == "all":
        pipeline = list(PASSES.items())
    else:
        pipeline = [(args.pass_name, PASSES[args.pass_name])]

    for pass_key, (pass_label, pass_fn) in pipeline:
        print(f"\nAFTER  [{pass_label}]:")
        print(SEP)
        pass_fn(module, ctx)
        printer.print_op(module)
        print()

    # Sanity check after lowering
    if args.pass_name in ("lower", "all"):
        import io
        buf = io.StringIO()
        Printer(stream=buf).print_op(module)
        remaining = [l.strip() for l in buf.getvalue().splitlines()
                     if "tensor_ops." in l]
        if remaining:
            print(f"  [WARN] {len(remaining)} tensor_ops.* op(s) still present:")
            for l in remaining:
                print(f"    {l}")
        else:
            print("  [OK] All tensor_ops.* ops eliminated after lowering.")

    print()


if __name__ == "__main__":
    main()
