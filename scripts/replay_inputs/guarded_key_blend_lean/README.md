# Preserve key norm and certify small-gate score changes

Take an original key x, a transformed key y, and a scalar t. Interpolate z = (1 − t)x + ty, then restore the length to ‖x‖ by scaling z. If z vanishes, use x. At t = 0 this map is exactly the identity. The bound holds for every real t and explicitly includes the fallback case.

The unnormalized displacement is |t|‖y − x‖. Restoring the length moves z by |‖x‖ − ‖z‖|, which is at most the unnormalized displacement by the reverse triangle inequality. The sum of those two moves bounds the restored key's displacement by 2|t|‖y − x‖.

For a fixed query q, the score error is at most ‖q‖ times this bound. Adding the budgets for two keys bounds the error in their pairwise score margin. An original margin strictly larger than that sum certifies the same winner. These guarantees give a measurable starting point for training a small direction gate and apply to the exact real computation. They do not establish a learned gain or rounded runtime agreement.

The eight theorems compile with warnings treated as errors. The separate generated SiLU fixture checks 512 gate-and-key pairs, exact identity initialization and 64 vanishing interpolations.

Use Lean 4.23.0, Mathlib v4.23.0 at `37df177aaa770670452312393d4e84aaad56e7b6` and Python 3.11.

```sh
sh check.sh /path/to/mathlib /path/to/lean /path/to/lake
```

[Norm-restored directional derivative](../norm_restored_key_gradient_lean/README.md) · [Observed trained/read geometry crossover](../tinystories_key_crossover_compile/README.md)
