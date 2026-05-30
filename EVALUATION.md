# Evaluation

## Goal

Evaluate the project by verifying that the compiler pipeline runs end-to-end and that the test suite passes.

## Metrics

- Pipeline execution: `python main.py`
- Unit test coverage: `python -m unittest tests.py`
- At least 5 test cases
- Successful pass/fail behavior for verification and shape checking

## Test cases

The repository includes tests for:

1. Dialect operations registration
2. Module construction and IR verification
3. Dead code elimination pass
4. Constant folding pass
5. Op fusion pass
6. Full pipeline execution via `main.py`

## Comparison

Baseline: no custom dialect, no pass pipeline.

This project demonstrates a custom dialect and transformation pipeline beyond a basic `xdsl` example, adding:

- custom operation definitions
- shape safety validation
- optimized rewrites
- dialect lowering into standard MLIR dialects

## Demo expectations

A successful run of `python main.py` should print:

- dialect registration summary
- IR generation output
- verification pass results
- optimization pass summaries
- lowering results
- final pipeline summary

A successful test run should print:

```text
Ran 5 tests in X.XXXs

OK
```

## Limitations

- The project is a prototype and not a full compiler backend.
- The type system is minimal and focuses on tensor shapes for the supported ops.
- Runtime code generation and execution are not part of this example.

## Future work

- add more tensor operations and attribute support
- improve shape inference and error reporting
- extend lowering to additional standard dialects
- add integration tests for generated IR
