# E067 · Terminal-bank row dependency

Consider the output of an expert bank as a family of rows. If the suffix maps each row independently and the objective reads only a registered row set, agreement on those rows forces exact equality of the objective. Each row map can differ and the loss can couple the registered outputs. Parameters, labels, and any other inputs to these maps are held fixed. The converse shows that an objective invariant to every omitted-row change factors through the registered-row projection.

For E298 and E306, the registered set holds the final position of each sequence. The intended suffix after the final bank is rowwise and the fixed terminal-only loss reads those positions. An arbitrary simultaneous perturbation vanishing on the registered rows leaves the objective constant. A single omitted scalar coordinate is a special case. Its real derivative exists and is zero even if the full objective is nonsmooth. If the full objective has a Fréchet derivative at the input, that linear map sends the entire omitted subspace to zero.

Two explicit two-row examples show why both hypotheses matter. Earlier mixing adds the first row into the selected second row. An auxiliary objective reads the first row directly after an identity suffix. Vary the omitted first row from 0 to 1 while keeping the selected row fixed. Both objectives change by 1 and have real derivative 1 along that path. Earlier-bank safety therefore requires its own dependency analysis.

The result establishes objective dependence and derivative support over exact real arithmetic. The E065 fold proof and the E298/E306 measurements address the separate problems of ordered FP32 accumulation and implemented CUDA behavior.

## Replay

Use Lean 4.23.0 at commit `50aaf682e9b74ab92880292a25c68baa1cc81c87`, a built ordinary Mathlib v4.23.0 checkout at commit `37df177aaa770670452312393d4e84aaad56e7b6`, and Python 3.

```sh
sh check.sh /absolute/path/to/mathlib /absolute/path/to/lean /absolute/path/to/lake
```

The replay verifies the source manifest, compiles with warnings as errors, regenerates the standard axiom audit for all eleven theorems, and rechecks the independent finite enumeration. The enumerator covers all binary objectives on two rows, nonlinear maps with a coupled selected loss, exact rational coordinate and multirow perturbations, the batched terminal mask, and both counterexamples.
