# Does the scorer need the older words in a memory record?

On previously opened UK minutes, masking all but six historical tokens increased loss. Masking both sides recovered much of that cost. Keeping the six local tokens and replacing the older historical text with text from a different genre also recovered the original score within the measured uncertainty. The frozen scorer is sensitive to how the two states are produced. These interventions do not establish that it needs the older words from the original record.

## One scorer, crossed interventions

The comparison reuses the 61,952 subwords and frozen fitted weights from the [contextual transfer study](../RESULT.md). The original cache lists, gate, compatibility mask, stored values and ordinary decoder probabilities stay fixed. The last token of every 32-position landmark keeps its position. A masked landmark attends only to its remaining tokens. A replaced landmark retains the last six tokens and a filled outer context. The donor is either another compatible record from the same list or a landmark from a different opened genre. The latter changes older text for 99.5% of eligible keys on UK minutes, 99.3% on Darwin, and 98.7% on Mill. The complete frozen-score reconstruction agrees with the archived cosine features to within $1.73\times10^{-6}$ before the original features are used as exact score anchors. [Protocol](PROTOCOL.md) · [Inputs and donor counts](input-receipt.json)

| Edit at fixed weights | UK minutes NLL change | Pooled books NLL change |
| --- | ---: | ---: |
| Keep six historical tokens | +0.001808 [+0.001232, +0.002384] | +0.000208 [−0.000065, +0.000490] |
| Keep six query tokens | +0.000629 [+0.000264, +0.000956] | −0.000084 [−0.000338, +0.000140] |
| Keep six on both sides | +0.000586 [−0.000047, +0.001201] | +0.000129 [−0.000124, +0.000388] |
| Replace older text from the same record list | −0.000152 [−0.000585, +0.000299] | −0.000100 [−0.000284, +0.000083] |
| Replace older text from another genre | −0.000039 [−0.000406, +0.000246] | +0.000009 [−0.000179, +0.000194] |

The main masking comparison exceeds the registered +0.00025 practical cost on minutes. Paired intervals resample meetings and book blocks, stratifying the pooled books by title. On the minutes, perplexity moves from **31.89522** with both full inputs to **31.95294** with a six-token key, **31.91528** with a six-token query, and **31.91393** with both shortened. Replacing older key text with text from the other genre gives **31.89396**. On books, the six-token comparison fails both the practical-cost and equivalence criteria. All of these panels had been opened before this diagnostic. [Grouped results and full dose curve](results.json)

## Why the crossed control matters

Write the normalized query and historical key as $q$ and $k$, and use subscripts $F$ and $S$ for the full and shortened inputs. The interaction between the edits is

$$q_F\cdot k_F-q_S\cdot k_F-q_F\cdot k_S+q_S\cdot k_S
=(q_F-q_S)\cdot(k_F-k_S).$$

If both vectors move from one coordinate axis to another, either edit alone takes their cosine from 1 to 0. Editing both restores it to 1. The interaction is 2 because the two displacement vectors are the same and have squared norm 2. Lean checks the identity for any finite coordinate set. In the minutes data, the median absolute cosine interaction is **0.757 at layer 4**. The two edits' NLL costs are also nonadditive. The joint edit costs **0.001850 [0.000892, 0.002805] nats/subword less** than the sum of the two one-sided edits. This second result is measured after centering, clipping, nonlinear score adjustment and probability pooling. It does not follow from the cosine identity alone. [Lean identity](CrossedContext.lean) · [Compiler audit](lean-verification.txt) · [Three-panel visual](https://www.raulv.dev/KAM/research-archive.html#successor-history-length)

An exploratory score reconstruction starts from the six-token cosine and adds the two one-sided increments, with or without their crossed term. Adding the one-sided increments and omitting the crossed term costs **0.003053 [0.001926, 0.004230]** nats/subword against full context on minutes. Retaining only the short cosine and crossed term is unresolved there and loses on the books, **0.000370 [0.000108, 0.000647]**. These already opened results argue against selecting a new fixed residual recipe from this test. [Component screen](component-screen.json)

## Replay

Reconstruct the opened and fresh inputs from the [parent reproduction instructions](../RESULT.md), including both landmark receipts and the original captured cosine and local probability arrays. Add the parent and parent fresh script directories to the documented Python module path. Copy this protocol, lock, and worker scripts into the run directory. Run the following from this script directory. Bounds and feature parity are checked by the scoring script. CPU replay of the final aggregated results is byte-identical. All three captures completed on HiPerGator L4s outside Bala. [GPU receipt](job-receipt.txt) · [CPU replay digest](cpu-replay.txt)

```bash
export PYTHONPATH="../:../fresh:${PYTHONPATH}"
python prepare_dose.py "$context_run" "$dose_run"
for panel in minutes2023 darwin mill; do
  python capture_dose.py "$dose_run" "$model" "$panel" --device cuda
done
python score_dose.py "$prior_root" "$context_run" "$dose_run" "$dose_run/results.json"
python component_screen.py "$prior_root" "$context_run" "$dose_run" "$dose_run/component-screen.json"
python plot_dose.py "$dose_run/results.json" "$dose_run/history-dose.png"
```
