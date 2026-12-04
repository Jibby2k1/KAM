# Earliest nearest attainable dose on a monotone grid

An index bracket covers the whole grid when every index lies at or before its lower end or at or after its upper end. Monotone represented dose puts every candidate dose outside the interval between those two doses. The nearer bracket dose is therefore globally optimal.

A lower-gap tie goes to the earliest representative of the lower dose. The lower bracket index may be at the end of a quantization plateau. A strict upper-gap win makes the upper bracket index the earliest global minimizer. The finite-grid proof also covers initial and terminal targets and characterizes the earliest lower-plateau index as the first point meeting its scalar level. The checked example uses doses 0, 1, 1, 3 at target 2. Both bracket endpoints 2 and 3 are nearest, while the first nearest index is 1.

The exact coordinate-map result in `RepresentedDose.lean` supplies scalar monotonicity when its hypotheses apply. This file proves the scalar search rule given monotonicity and exact comparisons of distances. It leaves the native precision implementation, floating accumulation and arithmetic parity to the separate instrument and its generated and native checks. A nearest result does not assert that the target is attained, in range or inside an experimental tolerance.

`check.sh` accepts the Lean 4.23.0 executable and a built Mathlib v4.23.0 checkout. It compiles with warnings treated as errors. The `#print axioms` output covers twelve results and includes only standard axioms. The natural-index cover theorem is axiom-free.
