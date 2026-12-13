# How many raw tokens can affect the answer?

[Radius.lean](Radius.lean) defines locality by agreement on every token from i−r through i. A layer that reads r positions back after one that reads s positions back can read at most r+s positions back. If the first bound applies from index t, use the composite bound from t plus the outer layer’s radius.

In the tested decoder the input mask counts at most four consecutive matches. For i ≥ 8 the extra test 2n ≤ i is automatic. The count is positive exactly when the current end flag and preceding inner flag both fire. The embedding combines at most one preceding token and this mask. The theorem assumes that implementation correspondence. Each block’s local transformation is assumed to respect its causal mask, including its residual path and pointwise normalization. There is no claim of formal correctness for PyTorch, GPU kernels or learned parameter values.

With r = 2, the inclusive length is 1+2+2+1 = 6 at i ≥ 12. With r = 15, it is 1+15+15+1 = 32 at i ≥ 38. Any subsequent pointwise readout preserves equality. The bounds describe possible dependence. A model can use less. [Six axiom checks](radius.log) use only standard axioms under Lean 4.23.0 with warnings treated as errors. The proof itself imports only Std.
