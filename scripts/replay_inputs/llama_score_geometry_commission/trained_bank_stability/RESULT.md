# Perturbation stability on frozen Llama attention banks

The frozen Llama 3 8B Instruct checkpoint supplied 12 attention banks from four generated input sequences across layers 0, 16 and 30. In each bank, the original query fixes an anisotropic radial target. The competing writes are single-head dot-attention writes in a Euclidean query ball around the same stock query. The comparison uses the same visible slots and applies the original per-head output projection. Quantization to a declared fixed-point grid changes the keys, values and that head's output projection. It leaves the other heads and the suffix outside the scope of this geometric measurement.

| Query radius relative to stock query norm | Positive nominal lower bound | Positive transported lower bound |
| ---: | ---: | ---: |
| 0.1% | 12/12 | 12/12 |
| 1% | 0/12 | 0/12 |
| 10% | 0/12 | 0/12 |

At the smallest radius, the mean nominal lower bound was **0.67894** in the Euclidean norm after the output projection. The mean remaining bound was **0.63160**. The average target and competing-write allowances were **0.02365** and **0.02369**. The zero bounds at the two larger radii leave the distances open.

This applies the Lean inequalities to represented Llama operands with ordinary FP64 arithmetic. The numerical result uses a fixed radial target and a Euclidean query ball for the competing dot writes. Matching score RMS is a separate experiment. [Lean statements and operational scope](../../robust_write_gap/README.md) · [Pooled job 54005326](assessment.safe.json)

A second replay compares the sharp transport bound and a direct query-ball bound on the same banks. [Sharper bounds across five query radii](sharper/RESULT.md)
