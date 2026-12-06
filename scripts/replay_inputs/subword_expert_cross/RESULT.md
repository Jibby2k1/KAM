# Does the local language model teach a better memory write?

A cache supplies a distribution over tokens retrieved from earlier text. When its prediction is mixed with that of a language model, training rewards it for complementing what the language model already predicts. In this experiment we change only the fixed local probabilities presented while training the cache head. This directly tests whether a stronger training partner makes the same occurrence-specific write generalize better.

Both training partners share the same 12-slot retrieval rule, fixed lexical-clause score, 3.3247% mixture weight, optimization schedule, and 35,328 GPT-2 subword targets per pass. They fit the same 577-parameter static and occurrence-specific write heads, from paired initializations, for five passes. The original count training data and the two write-data roles are unchanged. Checkpoints are chosen on 37,568 already opened development targets before anyone scores the new books. Each selected head is evaluated with **both** the count expert and frozen DistilGPT-2. Frozen model weights are shared across all arms. [Protocol](PROTOCOL.md) · [Fit seal](fit-seal.json) · [Prior occurrence study](../subword_occurrence_write/RESULT.md)

The held set contains **54,528 ordinary subwords** from 72 previously unused units in *Jane Eyre*, *The Time Machine*, and *Walden*. The frozen pretrained model may have seen these public texts during its original training. Source disjointness concerns the experiments and head fits here. Uncertainty intervals resample chapters within each book with all three matched seeds together. [Jane Eyre](https://www.gutenberg.org/ebooks/1260) · [The Time Machine](https://www.gutenberg.org/ebooks/35) · [Walden](https://www.gutenberg.org/ebooks/205) · [Source receipt](source-receipt.json)

## Held prediction

| Frozen decoder and cache | Brontë, 28,416 subwords | Wells, 12,288 subwords | Thoreau, 13,824 subwords |
| --- | ---: | ---: | ---: |
| Frozen decoder alone | 4.032669 | 4.001344 | 4.305068 |
| Fixed cache | 3.996482 | 3.958271 | 4.289141 |
| Count-trained occurrence write | 3.996482 | 3.958271 | 4.289141 |
| Decoder-trained occurrence write | 3.996482 | 3.958271 | 4.289141 |
| Decoder-trained type prototype | 3.996604 | 3.958230 | 4.289211 |

All entries are nats per GPT-2 subword. The count-trained type prototype also reproduced the fixed cache in every seed. **Both occurrence arms select pass zero in all three seeds.** Their held predictions match the fixed cache, regardless of deployment expert. The primary contrast and the training-by-evaluation-expert interaction are exactly zero. The tiny nonzero comparison with the decoder-trained type prototype comes from one seed selecting a nonzero checkpoint. The same-depth outer-key sham is null for the selected occurrence arm because its score multiplier is zero. [Full held crossing and intervals](summary.json)

The fixed cache improves frozen DistilGPT-2 by **0.03619 [0.02878, 0.04471]**, **0.04307 [0.02851, 0.05836]**, and **0.01593 [0.01000, 0.02220]** nats per subword. Perplexity falls from **56.41 to 54.41**, **54.67 to 52.37**, and **74.07 to 72.90**. A post hoc diagnostic that rotates only far continuation values within a fixed matching depth costs **0.00020–0.00034** overall and **0.00197–0.00372** on ambiguous rows. Rotating only the clause keys has a smaller effect than the cache as a whole. A unigram mixture at the same weight and visibility worsens all three books. The observed cache gain is tied to the retrieved distribution, while this rotation addresses a narrower path than replacing the entire cache. [Fixed-cache diagnostics](fixed-diagnostics.json)

![Training and development divergence, gradient reweighting, and held paired contrasts](../../../docs/demo/media/subword-expert-cross.png)

## Why the training signal changes without a held gain

Write the mixture's correct-token probability as $P=(1-g)b+gC$, where $g$ is the cache fraction, $b$ is the local expert's probability of the observed token, and $C=\sum_j w_jh_j$ is the cache mass on that token. Candidate $j$ has softmax weight $w_j$ and correctness indicator $h_j$. Differentiating the unit row score gives

$$
\frac{\partial(-\log P)}{\partial s_j}
= -\frac{g}{P}\,w_j(h_j-C).
$$

With the cache fixed, changing $b$ keeps the entire gradient direction in a row and replaces its inverse-probability weight. A more confident local prediction gives the cache a weaker training signal there. A shared parameter, such as a coefficient for recency, aggregates rows with different signs. Reweighting those rows can change its overall sign.

For example, suppose two rows share a score coefficient. Raising it helps the first row and hurts the second. With cache fraction 0.25, correct cache mass 0.5, candidate weight 0.5, and local correct-token probabilities 0.10 and 0.60, the two loss derivatives are about **−0.313** and **+0.109**. Swapping the local probabilities reverses the net direction without changing either candidate list.

On the opened development tape, changing the local expert changes the cosine between the stacked score gradient arrays to **0.608**. The recency and clause coefficients switch sign. The share of row gradient norm in the ambiguous panel moves from **48.3%** to **57.7%**. Similar changes appear on the read-training tape. The ambiguity panel uses the observed label only to summarize these results. Finite differences confirm the formula, and five [Lean lemmas](ExpertGradient.lean) check the ratio law, positivity, unsupported-target flatness, fixed-gate order, and a two-row sign reversal. [Gradient audit](gradient-audit.json) · [Axiom audit](lean-verification.txt)

The change is real during fitting. At pass five the occurrence head improves its own training loss by **0.00878** with counts and **0.00515** with frozen DistilGPT-2, while worsening matched development loss by **0.00349** and **0.00132**. The projections move from initialization in both cases. Changing the training partner reweights what this head learns. It does not fix the observed generalization gap. These results concern matched reads over fixed experts and candidates.

## Reproduce

Reconstruct the prior [subword inputs](../subword_occurrence_write/RESULT.md#reproduce) and retain the six earlier raw Gutenberg files used for paragraph overlap checks. Use the raw archive identities in the new source receipt and the same pinned DistilGPT-2 files. The original `frozen-fit` and `frozen-dev` probabilities are inputs to the new head fits. The [training probability receipt](frozen-training.json) pins the original HPG model and tape. If recomputing pretrained logits, use the same inference dtype and account for device-dependent rounding. The held scoring reads no output from the fresh books before checkpoint selection.

```sh
replays="$PWD/scripts/replay_inputs"
bundle="$replays/subword_expert_cross"
export PYTHONPATH="$PWD:$replays/subword_occurrence_write"
export OPENBLAS_NUM_THREADS=1
python "$bundle/frozen_cross_lm.py" "$previous" fit --device cuda
python "$bundle/capture.py" "$run" "$previous" "$original_openstax" "$new_openstax" "$earlier_gutenberg"
for seed in 881431 881449 881461; do
  python "$bundle/cross.py" fit "$run" "$previous" --seed "$seed"
done
python "$bundle/cross.py" seal "$run" "$previous"
for book in bronte wells thoreau; do
  python "$bundle/frozen_cross_lm.py" "$run" "$book" --device cuda
done
for seed in 881431 881449 881461; do
  python "$bundle/cross.py" score "$run" "$previous" --seed "$seed"
done
python "$bundle/cross.py" summary "$run" "$previous"
python "$bundle/fixed_diagnostics.py" "$run" "$previous"
python "$bundle/gradient_audit.py" "$previous" "$run/gradient-audit.json"
python "$bundle/plot_cross.py" "$run" /tmp/subword-expert-cross.png
```

The tape included 288 exhaustive prefix and edited-future checks and no exact token-window overlaps with the previous prepared roles. A separate CPU rerun reproduced fitted and held receipts, the seal, all twelve selected checkpoint-bytes digests and the aggregate exactly using cached frozen probabilities. HPG job **54365409** completed in 30 seconds on one UF DSI L4 and evaluated the pinned, unmodified decoder. [HPG receipt](hpg-job-receipt.txt)
