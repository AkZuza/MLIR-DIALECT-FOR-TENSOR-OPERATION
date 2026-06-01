"""
example/01_dialect.py
---------------------
Show the tensor_ops dialect — what operations are registered and what
categories they belong to.

Run from the project root:
    python example/01_dialect.py
"""
import sys
sys.path.insert(0, ".")

from dialect import TensorOpsDialect

dialect = TensorOpsDialect()

print("=" * 50)
print("  tensor_ops dialect — registered operations")
print("=" * 50)

categories = {
    "Binary (element-wise)": ["tensor_ops.add", "tensor_ops.sub",
                               "tensor_ops.mul", "tensor_ops.div"],
    "Unary / Activation":    ["tensor_ops.relu", "tensor_ops.sigmoid"],
    "2D tensor ops":         ["tensor_ops.transpose", "tensor_ops.matmul"],
    "Fused (compiler-only)": ["tensor_ops.add_relu"],
}

registered = {op.name for op in dialect.operations}

for category, op_names in categories.items():
    print(f"\n  {category}:")
    for name in op_names:
        status = "[OK]" if name in registered else "[MISSING]"
        print(f"    {status}  {name}")

print(f"\n  Total: {len(registered)} operations registered.")
print("=" * 50)
