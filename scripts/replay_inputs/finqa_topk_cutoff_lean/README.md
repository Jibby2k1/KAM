# Exact stable top-k support cutoff

This standalone Lean 4.23.0 module captures the deterministic count mechanism behind the E427 FinQA twin diagnostic. It works on a finite candidate pool under the stable total order actually used for ranking. Encode higher score as precedence and put the original source ordinal after the score key to resolve ties. Each candidate identity then has one ordered position. The proof does not constrain how a reader computes its scores.

Let `S` be a nonempty subset of the pool, `w` its worst row, and `g=|S|`. The one-based position of `w` equals `g` plus the number of nonrequired candidates ahead of it. The theorem `complete_iff_budget_and_blockers` verifies that all required rows are in top `k` exactly when `g≤k` and at most `k−g` nonrequired rows precede `w`. Separately, empty support is always complete.

The role theorems partition that preceding set into rival and background rows. Removing all background while keeping every required row leaves exactly the rival blockers, and removing all rivals while keeping every required row leaves exactly the background blockers. The total order is unchanged. When `g≤k`, those role counts prove four exhaustive explanations for full-pool failure. Rival rows alone may exceed slack, background alone may exceed slack, each may independently exceed slack, or the two roles may need to be combined. These are sufficient rank obstructions within a fixed ordering. Conditional rescoring after a pool change is a different operation.

The final two theorems construct four tie-free priority permutations on one shared pool of six rows. The two questions require one different row each, corresponding to equal-sized support sets. Originally each required row precedes its rival but sits fourth overall. After reordering, each sits second and its rival sits first. The same inventory therefore exhibits an increase in both-complete top-three support and a decrease in strict exclusive reversal. This is a logical compatibility witness and has no native FinQA provenance.

The independent executable checks all ternary raw score vectors on one through six candidates. It exhausts every support and nonrequired rival assignment, tests all budgets 0 through `n+1` on pools up to five and uses the E427 budget three on six. It independently sorts exact score and ordinal tuples, tests the explicit nonrequired cutoff and literally deletes each blocker role. The receipt records 878,040 nonempty and 3,096 empty support-budget cases, including 164,412 score ties at the cutoff.

## Verify

Use Lean 4.23.0 and a built Mathlib v4.23.0 checkout at revision `37df177aaa770670452312393d4e84aaad56e7b6`.

```bash
./check.sh /absolute/to/mathlib /absolute/to/lean python3
```

The replay verifies the source hashes, compiles under warnings as errors, checks the names and standard axiom sets of all 15 theorems and reconstructs the independent generated fixture. The package includes source, audit and fixture receipts. It requires no native data, model or cluster access.
