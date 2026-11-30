# Does the trained binding score have the right interaction?

The matched E5-head experiment solved almost no complete held-out quartets. A separate contextual reader scored much better after pooling two answer placements. A raw four-way score can fail because it prefers one candidate irrespective of the request, reacts to a single cue, or gets the joint interaction wrong. The stored continuous margins let us distinguish these mechanisms without fitting another head. [Matched E5 heads](NONLINEAR_QK_EVIDENCE_BINDING.md#five-seed-hipergator-results) · [Contextual prompt layouts](EVIDENCE_BINDING_PROMPT_LAYOUT.md)

## Remove the terms that do not describe binding

Write an unaligned score difference as $b+u x+v y+wxy$, with $x,y\in\{-1,+1\}$ describing requested role and assignment. Orient each score by multiplying by its gold sign, $xy$, after consistently naming the two candidates. The four signed values are $w+u y+v x+bxy$. Their mean is $w$. The remaining three coefficients reconstruct the deviations from that mean. If the worst negative deviation is $-\rho$, all four choices are strictly correct exactly when $w>\rho$.

Even an all-four-view correction that removes all three nuisance terms can solve the quartet with the same joint mean only when $w>0$. If the four signed margins are $(1,1,1,-3)$, their mean is zero. Deleting nuisance leaves four ties. The criterion assumes the original aligned margins and holds the joint component fixed. The diagnostic uses gold signs and all four counterfactual views in offline evaluation. [Exact expansion and feasibility theorem](EvidenceBinding.lean) · [Archive replay](../../scripts/analyze_kam_binding_interaction.py)

## Results from the frozen GPU scores

Each E5 corpus has 512 independent article pairs. Trainable rows average over their five original seeds before the article bootstrap. The first percentage requires four strictly correct original margins. The second counts a strictly positive joint mean. [Original receipt hashes and all intervals](../../results/nonlinear_qk_evidence_binding/interaction-summary.json)

| Corpus | Reader | Four correct | Positive joint mean |
|---|---|---:|---:|
| HotpotQA | Frozen E5 | 0.20% | 41.99% [37.70, 46.29] |
| HotpotQA | Affine Q/K | 0.04% | 42.03% [37.77, 46.37] |
| HotpotQA | SiLU Q/K | 0.08% | 41.99% [37.73, 46.37] |
| 2Wiki | Frozen E5 | 0.00% | 35.94% [31.84, 40.04] |
| 2Wiki | Affine Q/K | 0.12% | 35.82% [31.68, 39.96] |
| 2Wiki | SiLU Q/K | 0.00% | 35.90% [31.76, 40.04] |

The single-cue request-only and note-only controls had exactly zero joint mean in all audited records. In the fitted SiLU Q/K cells, the median absolute joint mean was about **0.00032** on HotpotQA and **0.00030** on 2Wiki. The median adverse deviation was **0.02695** and **0.02907**. Nuisance is much larger than the interaction, and keeping the same interaction when removing it still leaves the majority of quartets unsolved. This rules out score-offset repair alone as a general explanation for those fitted heads on these views.

On the separately selected contextual panel of 192 article pairs per corpus, pooling both candidate orders gave a positive joint mean on **192/192** in both corpora in each of the five layouts and four language conditions. In the body-first unfamiliar grammar and vocabulary condition, it solved all four pooled choices on **92.19% HotpotQA** and **98.44% 2Wiki**, while strict separate decisions in both orders solved **43.23%** and **56.77%**. Both ordering and nuisance matter for this reader after it encodes the relationship. The models, prompts and article panels differ between these two comparisons. They locate possible failure modes within each frozen setup. [Contextual prompts and frozen scores](EVIDENCE_BINDING_PROMPT_LAYOUT.md)
