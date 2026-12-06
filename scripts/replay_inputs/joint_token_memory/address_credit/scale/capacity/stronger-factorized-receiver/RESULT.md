# Stronger-backbone receiver calibration and untouched benchmark reference

The factorized receiver misses the archived feasibility rule on SmolLM2-1.7B. It improves slightly over the untouched short-context base. The matched mixture performs better in each of the three paired seeds, and a train-selected lexical-only cache nearly matches the mixture. The larger backbone and geometric selector remain frozen throughout this comparison.

## Archived likelihood

Train both 16-parameter receivers on 131,072 targets from 946 host groups. Choose one shared pair of cache weights using training likelihood alone. The selected weights are 0.025 for lexical and 0.010 for global. Report only the fourth pass of the matched training schedule on 49,152 archived validation targets from 324 independent host groups. The originally registered feasibility criterion requires the factorized receiver to improve over both matched mixture and untouched short on average and in two of three seeds.

| Model | NLL | Perplexity |
| --- | ---: | ---: |
| Factorized receiver | 2.273316 | 9.7116 |
| Matched mixture | 2.272819 | 9.7067 |
| Lexical only | 2.272877 | 9.7073 |
| Untouched short (256) | 2.274465 | 9.7227 |
| Untouched full (1,023) | 2.151935 | 8.6015 |

The factorized receiver loses 0.000497 nats/token to the matched mixture. Membership loss accounts for 0.000313 of the penalty and conditional token loss for 0.000184. They add exactly to the total. The factorized receiver improves predictions on misses and gives up more likelihood on hits, averaged over all targets. The label oracle chooses the highest probability assigned to the actual target among factorized, mixture and lexical on each example. Its NLL is 2.268927. This shows potential for selective use under the frozen predictions. The oracle observes the target and is a diagnostic. The untouched full context is considerably stronger than every short-context arm. These are archived calibration results with no held transfer outcome.

## Untouched classic reference

The original locked item IDs were re-encoded with the verified SmolLM2 tokenizer. All three sets retain 512 items. An exact check matched zero of 102,220 candidate 32-token sequences against 1,016,832 offsets in the adaptation training tape. Shorter examples remain and are counted separately. Upstream pretraining exposure is unknown. These use the same benchmark subsets and answer rules as the earlier project studies, with original positions and left-padding masks. Each task checks invariance to edited padding.

| Metric | Short context (256) | Full context (1,023) |
| --- | ---: | ---: |
| LAMBADA exact greedy span | 69.92% | 69.73% |
| HellaSwag summed log likelihood | 51.37% | 51.17% |
| HellaSwag character-normalized | 68.95% | 68.55% |
| ARC-Easy summed log likelihood | 77.73% | 77.93% |
| ARC-Easy character-normalized | 70.12% | 71.09% |

These scores establish the untouched base reference for later paired comparisons. The learned receiver has yet to be evaluated on these tasks. The model is the pinned [SmolLM2-1.7B Apache-2.0 base](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B/tree/effd688a12921b4cc83e3312b6feb579f70f9c71).

[Archived diagnosis](archival-diagnostic.json) · [Dose grid](archival-doses.json) · [Classic counts and source audit](classic-baseline.json)

## Why a helpful logit direction can overshoot

Let $p_i$ be the original probability of token $i$, $y$ the observed target, and $d_i$ the change in logit for token $i$. After adding the logit shift at scale $t$, the target gets probability $p_y e^{t d_y}/Z(t)$, where $Z(t)=\sum_i p_i e^{t d_i}$. Its negative log loss therefore changes by $\log Z(t)-t d_y$.

Write $\mu=\sum_i p_i d_i$. The same change is the sum of the first-order term $t(\mu-d_y)$ and the remainder $\log\sum_i p_i e^{t(d_i-\mu)}$. The remainder is nonnegative by convexity of the exponential. It is also the KL divergence from the original distribution to the shifted distribution. Adding one common offset to every logit gives zero loss change. Lean checks the exact additive split, nonnegativity and constant-offset case.

For three tokens with original probabilities $(0.50,0.30,0.20)$, take the middle token as the target and the logit direction $(0,2,4)$. The first-order term is $-0.60t$. The loss is minimized at $t=\log(2.5)/4 \approx 0.229$, dropping by about $0.070$ nats. At $t=1$, the first-order term is $-0.600$ and the remainder is $+1.213$, yielding a rise of $0.613$ nats. The third token grows quickly enough to overtake the target.

[Lean theorem](AdapterLogitCurvature.lean) · [Compiler and axiom audit](AdapterLogitCurvature.audit) · [Worked plot source](plot_adapter_curvature_example.py)
