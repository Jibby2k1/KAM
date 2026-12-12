# Capitalization, transfer and a one-bit safeguard

[Direct transfer and mixed training](../online/README.md)

**An output correction based on the visible prefix lowered PubMed-trained radial perplexity on C4 from 3,149.46 to 935.25.** The same correction lowered dot perplexity from 3,144.85 to 937.41. It uses no extra news counts, retraining or future tokens. This is a post hoc analysis of the [opened transfer panels](../domain/README.md). The result supports a shared output correction for this mismatch. It gives no special advantage to radial attention.

![Prediction with original probabilities, prefix counts and the mixture](guard.png)

## Where did the model fail?

Define the capital group as vocabulary tokens whose decoded bytes contain at least one ASCII letter A through Z. Among 4,915,200 training targets per source, news had 547,560 such targets (11.14%) and PubMed had zero. The arXiv evaluation had zero and C4 had 33,870 of 307,200 (11.03%). These counts describe the sampled, preprocessed text only.

| C4 loss per token in each group | Without ASCII capitals | With ASCII capitals |
|---|---:|---:|
| News dot | 5.416 | 6.026 |
| News radial | 5.404 | 6.027 |
| PubMed dot | 6.666 | 19.254 |
| PubMed radial | 6.663 | 19.287 |

Weighting by prevalence, the capital group accounted for 56.7% of the dot loss gap and 56.6% of the radial loss gap between training sources. Its contribution exceeded half in all nine starts for each model. On PubMed → C4 the radial model saved 2.155 millinats per total target on tokens without capitals but lost 3.619 on capital-bearing tokens. That yields the small overall disadvantage of 1.464 millinats. These are descriptive contributions. Capitalization can covary with topic, segmentation and context.

## Split the probability into two decisions

For each candidate token, multiply the predicted probability of its group by its conditional probability within that group. The model already provides both. On C4 the PubMed radial model spent 1.567 nats per token on the group decision alone. News radial spent 0.270. To isolate this channel, keep the input sequence and all within-group probabilities fixed and change only the group mass.

![Loss by group and fixed news priors](case.png)

A first diagnostic borrowed a fixed capital probability of 11.139% from news training counts, with half a count added per token type. The second also used the news unigram distribution within the capital group. Both use extra data. On arXiv, permanently reserving that probability for unused capital-bearing tokens raised radial perplexity from 182.77 to 205.68.

| PubMed → C4 | Original | Fixed news mass | Also news conditional |
|---|---:|---:|---:|
| Dot | 3,144.85 | 932.01 | 880.85 |
| Radial | 3,149.46 | 929.86 | 878.96 |

## Adapt without extra text

A binary Jeffreys predictor uses (c + ½)/(j + 1), where c of the j visible tokens contain capitals. Reset on each article. For example, the next token after four visible tokens with one capital-bearing token receives group probability 1.5/5 = 0.30. We keep the original model's conditional probabilities within both groups.

To limit the cost when the model is already well calibrated, start the original and prefix predictors with equal weight. After each target is revealed, multiply each weight by its probability of the observed group and normalize. Use the updated weights only for later tokens. Both predictors share the same within-group probabilities, so this also updates their relative likelihoods for the full token sequence.

| Train → test | Dot original | Dot prefix | Dot mixture | Radial original | Radial prefix | Radial mixture |
|---|---:|---:|---:|---:|---:|---:|
| News → arXiv | 550.85 | 509.96 | 512.32 | 547.24 | 506.03 | 508.37 |
| News → C4 | 240.61 | 260.41 | 241.19 | 238.08 | 257.58 | 238.63 |
| PubMed → arXiv | 185.75 | 188.73 | 186.50 | 182.77 | 185.70 | 183.51 |
| PubMed → C4 | 3,144.85 | 933.18 | 937.41 | 3,149.46 | 931.03 | 935.25 |

The mixture stayed below uniform perplexity (2,046) on PubMed → C4 for every start and both order means. The worst such mean was 953.05. It still lagged news-trained models substantially. The prefix-only rule also met its arXiv cost limit of 0.025 nats per token. The fixed and prefix rules changed the average architecture ranking on C4 with PubMed training, but only six of nine starts favored radial after prefix replacement.

## Why one bit?

Let A and B be the original and prefix probabilities of the whole target sequence conditional on its first visible token. Multiplying the sequential mixture predictions telescopes to (A+B)/2. This is at least half of either probability. Taking negative logarithms bounds the mixture's cumulative loss by the better predictor's loss plus log 2, or **one bit per article**. For 150 targets the maximum excess is 0.004621 nats per token on average within each article. The guarantee allows a larger penalty on a single token. It assumes both predictors and their starting weights are fixed before scoring the article. It does not account for choosing the grouping after examining these panels.

[Lean statements](Mixture.lean) · [Axiom audit](Mixture.audit). The four statements cover the log factorization, one-step mixture identity, telescoping products and log bound for positive likelihoods. They establish the algebra, leaving performance and implementation to empirical checks.

## Evidence and scope

The 18 single-L4 replay tasks used 895 GPU seconds. All 432 checkpoint hashes and training traces matched the earlier 72 fixed fits. Per-article loss discrepancies were below 8 × 10⁻¹⁵ nats. The replay split the group and conditional contributions at each position. We scored the later prefix and mixture rules offline from those contributions, using the equivalent sequence likelihood. A separate sequential fixture checked that identity. Prefix probabilities passed future-indicator perturbation checks and a beta-function likelihood check on all 4,096 prefixes. The mixture bound held across 294,912 article and model comparisons up to floating point precision. These reuse the same evaluation articles.

[Initial protocol](PLAN.md) · [Prefix follow-up](adaptive-plan.md) · [Mixture follow-up](mixture-plan.md) · [Replay](scale.py) · [Group calculation](case_eval.py) · [Prefix rule](prefix.py) · [Mixture](mixture.py)

Run `python analyze.py`, `python adaptive.py` and `python mixture.py` beside [group contributions](case.npz), [prefix summaries](prefix.npz) and [mixture summaries](mixed.npz) with NumPy. Training requires CUDA, the original screened arrays, a vocabulary group mask and news training counts. This analysis does not test the correction on fresh corpora or establish that the architecture improved during pretraining.
