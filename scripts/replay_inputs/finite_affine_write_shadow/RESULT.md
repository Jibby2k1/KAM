# Finite affine fitting versus a matched nonlinear write

The frozen nonlinear score edit supplies a concrete target write. The comparison fits a same-key affine score directly to that finite post-OV value, at the original stock-weighted score RMS budget and at a fourfold budget. The original tangent-fitted affine request is an independent control. The search cannot read terminal logits or next-byte labels. The same original native suffix receives all five arms.

## Physical results

| Role | Views | Tangent fit | Finite fit, same budget | Finite fit, fourfold budget |
| --- | ---: | ---: | ---: | ---: |
| TinyStories validation | 384 | 3 | 10 | 273 |
| WikiText project-held | 768 | 2 | 26 | 504 |

A joint match requires both post-OV write and centered full-logit errors within 10% of the corresponding nontrivial residual-to-stock distance. These counts retain all views across six fixed models. Every component passes its physical gates, including exact original stock and residual replay. The finite fit uses the same model, stock values and original keys.

At the original budget, direct finite fitting improves joint recovery over the tangent by **1.823 [0.521, 3.385] percentage points** on TinyStories and **3.125 [1.953, 4.557] points** on WikiText. Both intervals fall below the registered five-point geometry improvement. With four times the budget, **71.09%** and **65.63%** of views meet the joint tolerance. The wider comparison is prespecified descriptive evidence. Its explicit queries show that many observed mismatches can be removed by spending greater score RMS with the same keys.

| Role | Finite 1× median write error / target | Finite 1× median centered-logit error / target | Finite 4× median write error / target | Finite 4× median centered-logit error / target |
| --- | ---: | ---: | ---: | ---: |
| TinyStories | 0.2041 | 0.1877 | 0.0285 | 0.0216 |
| WikiText | 0.2235 | 0.2083 | 0.0271 | 0.0250 |

Several views with a reproduced write still miss the terminal tolerance. The two readouts cover different physical operations. Unmatched candidates leave finite feasibility unresolved. These roles were already used in earlier research and the report makes no next-byte loss claim. The WikiText source is the earlier project-held publisher training role.

## Checks and receipts

Optimization uses four fixed initial points, native stock probabilities and original prepared keys, with matching search limits across budgets. Each proposed score row is independently reconstructed from its query shift, its represented RMS checked against the allowed radius, and its requested write independently reproduced. Original stock and residual logits agree bitwise in both corpora. The TinyStories tangent reproduces the prior E729 selected-dose count exactly.

TinyStories Joel RTX PRO 6000 job **53989301** and WikiText job **53989302** completed. [Prospective design](PROSPECTIVE_E739.md) · [TinyStories receipt](tinystories.safe.json) · [WikiText receipt](wikitext.safe.json) · [Prior tangent and Lean proof](../affine_write_shadow/RESULT.md)
