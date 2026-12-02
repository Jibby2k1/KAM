# E463 single-query center prediction

The fitted predictor receives a single visible document’s original candidate inventory. It estimates the common query-vector center from the inventory mean. The scorer then receives one current query plus that same inventory, and applies a fixed common candidate score correction. Fit and tuning use query features only. The true center of a held question pair is reserved for the evaluation oracle. The fixed global mean and donor-shuffled regression use the same feature roles.

## Generated results

In the inferable world conditional centering raised strict reversal from 95/320 for the global center to 320/320. The gain was +70.31 percentage points with a paired nested 95% interval of [+63.44,+77.19]. Frozen strict was 90/320 and the donor control 109/320. Center RMSE was .00258 for the conditional prediction and .64012 for the global baseline. In the independent world conditional, global and donor all reached 89/320 strict and had center RMSE about .65. The controlled orientation reversal remained impossible in both worlds and all arms, including the true paired-center oracle.

Completion went in a different direction. In the inferable world the frozen score recovered all annotated support on 492/640 endpoints at five. All three fitted center variants had 0/640 in exact stored-score sorting. The evaluation oracle had 222/640. The separate post hoc `PRECISION_E463.safe.json` explains the gap. Centering flattened the shared support and neutral distractors to a score span ≤6.22×10⁻¹⁵. A 10⁻¹⁰-bin stable-ordinal sensitivity restored conditional completion to the oracle’s 222/640. This changes no registered output or estimator. The large drop from 492/640 to 222/640 persists even with the exact oracle and the numerical tie sensitivity. Thus invertible center estimation and strict reversal alone do not establish useful ordinary retrieval. The constructed common score supported shared evidence.

## Exact margin relationship

For an opposed exclusive pair, let `d` be half the observed query difference projected on the key contrast and `r` be the unremoved center error projected on the same contrast. After applying the common estimated center, the two directed margins are `d+r` and `d−r`. Their sum is `2d`, and the smaller is exactly `d−|r|`. Positive strict margins need `d>|r|` on every required pair. The worst whole-twin margin is the minimum of these expressions over the pair product. A uniform residual bound supplies a sufficient lower margin, and a nonpositive direction on any required pair cannot be fixed by an estimate common to both queries. `CenterResidualMargin.lean` verifies the scalar relation and the uniform whole-pair bound. E454 already verifies the common-score midpoint invariance in the original score coordinates. The generated program independently checks 625 exact rational instances.

## Replay

Use Python 3.11 with NumPy. The generated original run and numerical sensitivity are separate commands. A checked Lean replay requires Lean 4.23.0 and Mathlib commit `37df177aaa770670452312393d4e84aaad56e7b6`.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
shasum -a 256 -c E463_STAGE.sha256
python -B run_e463.py > generated-replay.json
cmp GENERATED_E463.safe.json generated-replay.json
python -B precision_diagnostic_e463.py > precision-replay.json
cmp PRECISION_E463.safe.json precision-replay.json
./check_lean.sh /absolute/path/to/mathlib /absolute/path/to/lean /absolute/path/to/python3
```

The actual result is generated only. `NATIVE_DESIGN_E463.md` describes a same-cohort MASH diagnosis and distinct gated primary holdout. It adds ordinary completion safeguards before any new native deployment claim.
