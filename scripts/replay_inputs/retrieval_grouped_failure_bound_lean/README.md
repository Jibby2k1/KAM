# Counting unavoidable errors under a residual norm budget

For each group of required comparisons, take a nonnegative certified combination of its signed row features. Let C_g be the combined contrast and d_g its total required correction beyond the identity backbone. A residual W of norm at most B has group deficit d_g−〈W,C_g〉. It lies in the interval from d_g−B‖C_g‖ to d_g+B‖C_g‖. If every comparison in the group succeeds, its deficit is nonpositive.

The sum over all groups has a lower bound Σ_g d_g−B‖Σ_g C_g‖. Summing the contrast vectors before taking the norm preserves cancellation. Suppose F is the set of failed groups. Only F can account for a positive aggregate, and its contribution is bounded by its signed individual upper caps. If the r largest nonnegative caps sum to less than the global lower bound, more than r groups must fail.

A group whose deficit has positive lower endpoint is forced to fail. This remains true when different trials force different groups. Subtract the signed upper allowances of those groups from the global lower bound, then ask how many of the remaining largest positive allowances are needed. The subtraction can use a negative signed upper for a group forced by a different witness. For disjoint components, independently verified failure-count lower bounds add. When witness groups overlap, the disjointness premise is essential.

Every two-endpoint group has a rank-at-most-two contraction. Its squared norm is the sum of the two dyad squared norms plus twice the product of the corresponding query and key inner products. The Lean replay proves that identity along with the signed interval, threshold cap, forced-set accounting and disjoint count composition. A separate fixed-source replay evaluates these bounds on labelled ConditionalQA capacity and independently checks generated sign-cell and rational contractions. [Native diagnostic](../conditionalqa_partial_capacity/RESULT.md)

## Replay

Eleven theorem statements compile using Lean 4.23.0 and compiled Mathlib at commit 37df177aaa770670452312393d4e84aaad56e7b6. Warnings are errors. The axiom audit admits only the standard library axioms. [Compiler output](lean-audit.txt)

    sh check.sh /absolute/mathlib /absolute/lean/bin/lean /absolute/python3.11
