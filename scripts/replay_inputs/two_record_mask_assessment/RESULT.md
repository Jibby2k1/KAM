# What survives when the source loses its direct read?

Untouched Llama 3 8B Instruct was tested on **128 fresh generated families**. Each family has two code–drawer assignments over the same token inventory. The source code words swap their assigned drawers, while query and menu stay fixed. The primary response (D) sums the raw true-minus-other code margins over both worlds. The prospect requires a direct-cut mean of at least one logit and a paired 95% lower bound above zero.

| Physical mask | Strict both worlds | Mean paired (D), logits | Paired 95% interval |
| --- | ---: | ---: | ---: |
| No cut | 128/128 | 20.959 | [20.599, 21.315] |
| Full source exit cut | 0/128 | 0.000 | [0.000, 0.000] |
| Full near sham | 128/128 | 20.744 | [20.356, 21.135] |
| Full far sham | 128/128 | 20.688 | [20.323, 21.053] |
| Direct source-to-readout cut | 128/128 | 19.980 | [19.636, 20.316] |
| Direct near sham | 128/128 | 21.393 | [21.031, 21.755] |
| Direct far sham | 128/128 | 21.034 | [20.672, 21.395] |

The direct cut passes the registered relay test. Its signed difference from no cut is **−0.979 [−1.118, −0.841]** logits, from the direct near sham **−1.413 [−1.558, −1.265]**, and from the direct far sham **−1.054 [−1.195, −0.912]**. The intervals resample 16 families per balance cell across eight cells with every arm and world paired, using the same 8,192 draws. All arms get zero exact unrestricted first tokens in both worlds. [Registered protocol](PROSPECTIVE_E573.md) · [Independent owner grade](assessment-grade.safe.json)

The full active cut makes every represented logit agree bit for bit across worlds on all 128 families. The common forced SDPA MATH BF16 path includes exact no-op and repeated-call checks on the first eight families and exact pre-readout snapshots under each direct edit. The mask edits remove input edges at all layers. The surviving signal establishes effective indirect dependence under the direct-cut computation. The exact nonidentifiability example shows why this result does not determine a particular relay's contribution under the original mask. [Numerical evidence](technical.safe.json) · [Exact causal interpretation](../relay_intervention_identifiability_lean/README.md) · [Original-mask follow-up prospect](PROSPECTIVE_E585.md)

HiPerGator Joel GPU job **53934040** sealed all seven score arrays. UF DSI CPU job **53937812** authenticated those arrays and independently checked the full bitwise null before producing a label-free mathematical projection. The local owner verified the projection and applied the original E579 statistics with the key held locally. The generated full-array and projected grade paths agree exactly in their scientific summary. [Original score seal](score.safe.json) · [Grade statistics and generated replay](E579_SOURCE_V1.tar.gz)
