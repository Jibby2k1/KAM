# Can learned interactions read better from the same cache?

A cache can fail because the continuation is missing, because its score assigns too little weight to a useful record, or because the final predictor trusts the cache at the wrong time. This study changes the score only. Every arm reads the same 12-record-or-fewer prefix retrieval tape, produces a normalized distribution over continuation bytes, and uses the same frozen Bayesian trust rule and suffix-count expert.

Both learned arms have eight parameters, fit on the same 65,536 OpenStax development bytes. Each uses the same four named inputs for every candidate: suffix length, recency, candidate-value multiplicity, and the training-only bigram probability of its proposed byte after the currently visible byte. The separable residual uses linear and squared features. The interaction residual uses the same linear features and four products. Both add the already frozen lexical logits as an offset. The lexical offset itself includes a length–age product. This comparison isolates the value of adding trainable products relative to adding one-feature curvature on this representation.

The fixed safety mixture allocates roughly 0.8% of the final prediction to the unconditional training-byte distribution. Its weight is set once on the same development tape and shared across all rerankers. Ordinary held predictions cover all 131,072 selected bytes from 16 separate Federal Reserve meeting minutes. The minutes use one institution's genre, and repeated normalized paragraphs are excluded across minutes and against prior prepared sources. There are zero exact scored-window overlaps with the earlier inputs in the protocol or within these two panels. Each uncertainty interval resamples meetings within one year and holds the three paired training exposures fixed. [2018 archive](https://www.federalreserve.gov/monetarypolicy/fomchistorical2018.htm) · [2019 archive](https://www.federalreserve.gov/monetarypolicy/fomchistorical2019.htm) · [Protocol](PROTOCOL.md) · [Source receipt](source-receipt.json)

| Arm | 2018 minutes | 2019 minutes |
| --- | ---: | ---: |
| Fixed lexical, no safety smoothing | 1.22670 | 1.19657 |
| Fixed lexical, smoothed | 1.21866 | 1.19083 |
| Uniform candidate weights, smoothed | 1.36107 | 1.32650 |
| Separable residual, smoothed | 1.21912 | 1.19138 |
| Interaction residual, smoothed | **1.21826** | **1.19041** |

Losses are nats per byte. The interaction gain over the fixed smoothed reference is **0.00040 [−0.00001, 0.00075]** and **0.00041 [0.00025, 0.00056]**. Its gain over the matched separable residual is **0.00086 [0.00066, 0.00102]** and **0.00097 [0.00075, 0.00120]**. The registered **0.005** criterion fails. Smoothing the frozen predictor alone gains **0.00804** and **0.00575**. Rotating the distant continuation identities within each row after scoring costs **0.18853** and **0.17405**. This last intervention quantifies reliance on aligned distant continuations for the whole predictor. It leaves record scores and the within-row continuation multiset fixed and allows future trust to respond to the altered expert evidence. The magnitude does not estimate a gain from the learned interaction terms. [Held summary](summary.json)

![Three panels show optimization, held contrasts with smoothing, and the learned length–recency score surface.](../../../docs/demo/media/learned-memory-read.png)

## What constrains the learned read?

The right panel shows an interaction-minus-separable score slice with multiplicity fixed at 0.5 and the square-root bigram feature at 0.25. The shared lexical term cancels from this slice. Correct candidates lie more toward longer matches and repeated proposed continuations in both years. For example, in the first seed in 2018 the centroids for scaled length and multiplicity are (0.46, 0.66) for correct candidates and (0.18, 0.30) for distractors. The first two principal components explain about 87% of the four-feature variance. These are descriptive geometry checks on all retained candidates. The parts of the displayed surface where no candidates occurred are still valid evaluations of the fitted functions.

When the correct byte is available, the interaction model raises mean correct-cache probability only from **0.69940 to 0.69963** in 2018 and from **0.69299 to 0.69342** in 2019. In each year the interaction improves loss when the target is among the candidate values, while loss increases when it is absent. On the latter subset, the current cache has zero probability for the observed byte under both scorers. A change in the prior trust state can still move the final loss. Restoring the original trust before the current prediction, while using the learned candidate weights, separates the immediate component from the contribution mediated by prior trust. The immediate gains over the fixed reference are **0.000195** and **0.000280** overall, and the state-mediated increments are **0.000203** and **0.000134**. These are descriptive post hoc interventions on identical prefixes without retraining.

A label-aware check holds the fixed trust path constant and assigns the entire cache mass to a correct candidate whenever one exists. It saves **0.1991** and **0.2019** nats per byte. This is an oracle for the immediate read at fixed trust. It sees the answer and never updates trust from its oracle reads. Candidate coverage is therefore consistent with substantially better immediate predictions than these scores manage. It does not supply a deployable gain or a global optimum for a recurrent learner.

## Worked score update and verified scope

Suppose the cache gives 30% total mass to the correct byte, and a particular correct candidate holds 20% of the total mass. Doubling that candidate's unnormalized weight expands the denominator by 0.20 and the correct numerator from 0.30 to 0.50. The new correct mass is $0.50/1.20=0.4167$. More generally, if total correct mass is $M$, that candidate initially holds $alpha$, its correctness is $c$, and its unnormalized weight is multiplied by $s$, then the change is
$$
    M' - M = rac{(s-1)alpha(c-M)}{1+(s-1)alpha}.
$$
A shared offset on every logit multiplies all weights by the same positive factor, so it cancels. On an unsupported target, the unsmoothed predictive probability is $(1-0.75p)C(y)$ if there is a cache and $p$ is predictive heavy trust. Under fixed trust, rescoring alone cannot affect that byte.

[Lean](CacheRead.lean) checks the finite mass identity and its sign, common-scale invariance, and both the formula and trust monotonicity on unsupported targets. The [axiom audit](lean-verification.txt) gives the dependencies. This experiment changes four low-dimensional candidate features and keeps both the representation upstream of the tape and the byte model frozen.

## Reproduce

Prepare the original [OpenStax and later books](../openstax_bayes_switch/RESULT.md#reproduce), [Gutenberg books](../gutenberg_bayes_switch/RESULT.md#reproduce), and [court opinion source tapes](../conditioned_cache_trust/RESULT.md#reproduce). Retain the raw court PDFs for paragraph checks. Use NumPy, SciPy, PyTorch, Matplotlib, bs4, and pypdf 6.4.2. Save the two archive pages as `index-2018.html` and `index-2019.html` under `$run/raw`. Place the locked protocol at `$run/PROTOCOL.md`. Save the archived minutes from the receipt as named by their URLs in the same raw directory, with a sorted newline-separated filename list at `$run/raw/selection.txt`. Check raw SHA-256 identities against the receipt.

```sh
replays="$PWD/scripts/replay_inputs"
bundle="$replays/learned_memory_read"
export PYTHONPATH="$PWD:$replays/conditioned_cache_trust:$replays/openstax_bayes_switch:$replays/openstax_recurrent_cache:$replays/gutenberg_bayes_switch"
python "$bundle/prepare_minutes.py" "$run" "$original_openstax" "$new_openstax" "$gutenberg" "$court"
for seed in 881431 881449 881461; do
  python "$bundle/evaluate_read.py" fit "$run" "$original_openstax" "$new_openstax/fit-seal.json" --seed "$seed"
done
python "$bundle/evaluate_read.py" seal "$run" "$original_openstax" "$new_openstax/fit-seal.json"
for seed in 881431 881449 881461; do
  python "$bundle/evaluate_read.py" score "$run" "$original_openstax" "$new_openstax/fit-seal.json" --seed "$seed"
done
python "$bundle/evaluate_read.py" summary "$run" "$original_openstax" "$new_openstax/fit-seal.json"
python "$bundle/plot_read.py" "$run" /tmp/learned-memory-read.png
```

The scalar reverse recurrence agrees with independent autodiff within 5e-16 on the synthetic fixtures. The largest final projected gradient over all starts is 1.93e-7. On the development tape, the unsmoothed fixed reference matches the previous independent implementation. All 160 tape checks compare against a slow causal read or a future-suffix replacement. A second CPU fit and scoring run reproduced the sealed fit receipts, every held receipt and the summary byte for byte.
