# E049 · Preserve a fixed reduction when rows move

Changing the physical row count or address leaves a deterministic operation tree unchanged if it reads exactly the same inputs in the same order. Lean checks this for arbitrary deterministic binary arithmetic and for a two-stage partition reducer. The result needs no associativity assumption. With associative exact addition, the sum of the partition sums equals the flattened sum.

A three-value example checks the importance of the order. Round ties to even on the local two-unit grid above 255 in magnitude. Group 256 and 1 first and their sum rounds to 256. Subtracting 256 then yields 0. Group 1 and −256 first and get −255, so adding 256 yields 1. The independent fixture confirms the same witness under a BF16 bit-truncation-and-rounding routine. [Lean source](FixedReductionSchedule.lean) · [Independent integer fixture](integer-fixture.json)

The proof models a fixed tree and exact input alignment. CUDA compilation, input layouts, arithmetic contraction and launch dispatch must establish that both paths use the same deterministic operator. The [generated Triton comparison](../lambada_fixed_order_projection/README.md) tests these conditions on particular software and hardware. It also measures the possibility of a slower, numerically stable path.

## Standalone replay

Nine statements compile with warnings as errors on Lean 4.23.0 and Mathlib v4.23.0. The compiler check compares the live axiom report to the frozen one and replays the independent fixture. [Axiom report](lean-audit.txt)

```sh
./check.sh "$MATHLIB_CHECKOUT" "$LEAN_EXECUTABLE" "$LAKE_EXECUTABLE"
```
