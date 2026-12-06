# Does writing a separate context for each occurrence improve subword prediction?

A repeated token can stand for different things in different passages. A token-type memory averages its prior contexts into one write. An occurrence memory stores a separate representation of the older clause at each write. This experiment gives both models exactly the same candidate tokens, match depths, positions, and output mixture. It asks whether learning from the distinct older clauses helps ordinary next-subword prediction.

The memory addresses up to 12 previously observed values over 2,048 tokens. The static and occurrence heads use the same 577 parameters, shared query/key projection shape, unit normalization, and zero-initialized multiplier on the score residual. The type prototypes come only from the count-training chapters; the occurrence arm sees a 48-coordinate signed sketch of a naturally bounded older clause at the actual position. The fixed offset uses suffix depth, recency, and a lexical overlap between the older clauses. The target token is used for likelihood after the distribution is formed. No candidate key uses the future target.

Both heads use **35,328 different training targets per pass**, with five scheduled passes, three paired initializations, and selection on the same **37,568** opened-development targets. Train chapters come from previously evaluated Economics and Philosophy, and calibration and checkpoint selection use the separate previously opened Government and History chapters. Smoothed counts and the type prototypes use original Sociology and Psychology training. The held **65,280** GPT-2 subwords are from 85 previously unused chapters or stories. Token windows are nonoverlapping at their scored positions. The source receipt gives the plain-text hashes, the earlier-role duplicate check, and the GPT-2 tokenizer SHA-256. [Darwin](https://www.gutenberg.org/ebooks/1228) · [Dickens](https://www.gutenberg.org/ebooks/1400) · [Doyle](https://www.gutenberg.org/ebooks/1661) · [Protocol](PROTOCOL.md) · [Source receipt](source-receipt.json)

## Held ordinary prediction

| Arm | Darwin, 10,752 subwords | Dickens, 45,312 subwords | Doyle, 9,216 subwords |
| --- | ---: | ---: | ---: |
| Smoothed suffix counts | 7.97285 | 7.66920 | 7.32627 |
| Counts with nearest candidate | 7.60017 | 7.33872 | 7.13425 |
| Counts with depth–recency scorer | 7.24361 | 7.00632 | 6.82684 |
| Fixed older-clause scorer | 7.24313 | 7.00520 | 6.82595 |
| Learned type-prototype residual | **7.24269** | **7.00464** | **6.82543** |
| Learned occurrence-write residual | 7.24313 | 7.00520 | 6.82595 |
| Hindsight oracle on the same candidates | 7.03613 | 6.80882 | 6.63616 |

Losses are nats per GPT-2 subword. Chapter-paired intervals propagate variation within a work and keep the three fitted seeds paired. The occurrence arm fails the registered gain criterion. The prototype wins by **0.000447 [0.000256, 0.000624]**, **0.000564 [0.000438, 0.000687]** and **0.000523 [0.000299, 0.000740]**. All seeds selected the zero-gain occurrence checkpoint, so that arm is exactly the fixed clause scorer and its planned occurrence-only sham changes no prediction. The static type-prototype arm selects passes 3, 2 and 1. Development loss for the occurrence arm increases by around 0.0042 nats/subword by pass five. [Held intervals and checkpoint receipts](summary.json)

![Occurrence-write development trajectories, held loss changes, and hindsight ranking headroom](../../../docs/demo/media/subword-occurrence-write.png)

## Availability and the causal role of the stored clause

An ambiguous target has two distinct token values among its candidates. A correct candidate more than 128 tokens away and an incorrect candidate tie at the greatest matched suffix depth. The works have **1,111**, **5,067**, and **1,147** such targets, spread across all 85 chapters. Every work passes the registered support thresholds. The label-aware oracle improves the fixed clause read by **0.2070**, **0.1964**, and **0.1898** nats per ordinary subword. On the ambiguous subpanels the gains are **1.022**, **0.968**, and **0.952**. The oracle keeps the mixture weight and candidate set fixed and sees the target. It measures the value of perfect addressing within these lists, without establishing that the query identifies the key.

In a post hoc intervention, rotating only the fixed older-clause features of far slots of equal suffix depth increases loss on ambiguous targets by **0.00438**, **0.00425**, and **0.00255**. The Doyle interval includes zero. Each slot retains its value, depth, age, and candidate membership. This estimates the causal effect of older-clause alignment on the fixed reader and differs from the null intervention on the disabled learned residual. Both comparisons keep the underlying prefix unchanged. [Post hoc alignment and gradient audit](alignment-preflight.json)

A simple bound explains why a type prototype or coarse clause key can be limiting in the right setting. Suppose two equally likely contexts require distinct continuations but the collapsed prediction is the same probability vector. The two target probabilities $p,q$ satisfy $p+q\le1$, so $pq\le1/4$ and the average log loss is at least $\log2$. Giving 80% probability to one target and 20% to the other yields about 0.916 nats per target. Keeping the occurrence separate permits different predictions. The theorem assumes an actually collapsed prediction across a balanced pair. This test does not certify that the real passages collapse under a given representation. [Lean proof and prefix invariance](Occurrence.lean) · [Axiom audit](lean-verification.txt)

## Frozen pretrained reference

The frozen model uses the same GPT-2 token windows and the same cache candidates. Development fits one scalar cache weight of **3.32%**, with no adjustment on the held books. The model is a read-time reference because its original pretraining corpus may contain these public texts. It is not a controlled pretraining comparison with the count models. [DistilGPT-2 checkpoint](https://huggingface.co/distilbert/distilgpt2/tree/2290a62682d06624634c1f46a6ad5be0f47f38aa)

| Held work | Native NLL | Fixed cache NLL | Native perplexity | Fixed cache perplexity | Gain with fixed cache |
| --- | ---: | ---: | ---: | ---: | ---: |
| Darwin | 4.00384 | 3.94146 | 54.81 | 51.49 | 0.06239 [0.04849, 0.07533] |
| Dickens | 3.74976 | 3.69973 | 42.51 | 40.44 | 0.05003 [0.04318, 0.05742] |
| Doyle | 3.63753 | 3.59159 | 38.00 | 36.29 | 0.04594 [0.03555, 0.05737] |

The learned occurrence write remains disabled and the prototype changes loss by only -0.000133 to -0.000049 against the fixed clause read. Rotating only the far value identities within each matched depth after scoring worsens loss by 0.00059–0.00075 nats per subword relative to the unrotated cache. A unigram mixture at the same weight and visibility mask gives gains of -0.01406 to -0.01384 against frozen DistilGPT-2. These two post hoc reference diagnostics hold the local prediction fixed.

HPG job **54364501** completed on one UF DSI L4 in 33 seconds. The output hashes, tokenizer and model revision, and input-window identities were verified locally. [Frozen comparison](frozen-summary.json) · [HPG job receipt](hpg-job-receipt.txt)

## Reproduce

Reconstruct the original [OpenStax and additional books](../openstax_bayes_switch/RESULT.md#reproduce) and [Gutenberg source inputs](../gutenberg_bayes_switch/RESULT.md#reproduce), retaining the three prior texts. Copy the new protocol into a clean run directory. Save the three plain-text inputs at `raw/1228.txt`, `raw/1400.txt`, and `raw/1661.txt` from their source URLs, and the pinned DistilGPT-2 files under `model/`. The tokenizer and model checkpoint pin is `2290a62682d06624634c1f46a6ad5be0f47f38aa`. Install NumPy, SciPy, Torch, tokenizers, transformers, and Matplotlib.

```sh
bundle=scripts/replay_inputs/subword_occurrence_write
export OPENBLAS_NUM_THREADS=1
python "$bundle/prepare.py" "$run" "$original_openstax" "$new_openstax" "$gutenberg"
python "$bundle/qualify.py" "$run"
for seed in 881431 881449 881461; do
  python "$bundle/occurrence.py" fit "$run" --seed "$seed"
done
python "$bundle/occurrence.py" seal "$run"
for seed in 881431 881449 881461; do
  python "$bundle/occurrence.py" score "$run" --seed "$seed"
done
python "$bundle/occurrence.py" summary "$run"
python "$bundle/alignment_preflight.py" "$run"
python "$bundle/plot_occurrence.py" "$run" /tmp/subword-occurrence-write.png
for work in dev darwin dickens doyle; do
  python "$bundle/frozen_lm.py" "$run" "$work" --device cuda
done
python "$bundle/frozen_compare.py" "$run"
```

Across five roles, all 720 sampled tape checks compare cached retrieval and keys to an exhaustive prefix query and an edited future. The only exact duplicate window exclusion is in opened development. No new held window duplicates another scored role or any full 129-token window in the count-training chapters. The auxiliary finite-difference fixture checks the model gradients at a nonzero gain and verifies the projection gradient is zero at the common initialization. Independent CPU fitting and scoring reproduce the six selected checkpoint digests, fit seal, held receipts, and summary byte for byte.
