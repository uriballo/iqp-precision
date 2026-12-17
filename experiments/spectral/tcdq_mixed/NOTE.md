# tcdq_mixed

A copy of PennyLane's tcdq, `pennylane2/labs/tcdq` at PennyLane commit
b51d11a9fc1bba7d38b546963df47d2907f5578a (Copyright 2026 Xanadu Quantum Technologies Inc., Apache License 2.0, see
`LICENSE`). The files are unchanged except for `../patch/tcdq-precision.diff`, which adds an optional `precision`
argument (`QuditCircuitConfig.precision`, a `QuditPrecision` of rounding functions) to the qudit estimator. With the
default `None` the estimator is bit-identical to stock tcdq (`check_mixed.py` checks loss, gradient and four training
steps). Reproduce: copy the upstream directory and `git apply ../patch/tcdq-precision.diff` from the repository root.
