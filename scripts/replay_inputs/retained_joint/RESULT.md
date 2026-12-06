# Does keeping a record help when the decoder learns with it?

A two-token memory can keep the earlier record identity or draw the next token independently from the same old set of values. Both designs see the same prefix and use the same formula for deciding how much to trust their old lookup. The first observed token restricts which old records can supply the second only in the retained arm.

Each arm trains a 6,846,084-parameter, two-layer causal transformer from scratch for 1,048,576 GPT-2 subword targets per seed, paired across three seeds. The primary comparison matches trainable parameter slots, candidate records, sequence order and optimizer. The fresh-cache and local-only references have inactive cache scalars. The cache scores and mixture coefficients learn jointly with the decoder. Checkpoint selection uses 29,440 already opened philosophy and economics targets. Every arm selects the last of the six saved ages. The 389,248 distinct training targets come from sociology and psychology chapters. [Registered protocol](PROTOCOL.md) · [Fit source](fit-source.json)

## Held likelihood and the replication criterion

| Intact held cohort | Targets | Local-only PPL | Fresh-cache PPL | Independent PPL | Retained PPL | Retained gain over independent | Frozen identity gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2022 FOMC minutes | 12,288 | 1596.65 | 506.51 | 456.62 | 438.01 | 0.04162 [0.03383, 0.05054] | 0.04334 [0.03464, 0.05240] |
| 2023 FOMC minutes | 12,288 | 1638.15 | 431.49 | 376.68 | 357.57 | 0.05207 [0.04435, 0.06078] | 0.05371 [0.04381, 0.06476] |
| Books, pooled | 82,944 | 1243.18 | 683.34 | 651.79 | 638.46 | 0.02066 [0.01824, 0.02301] | 0.01088 [0.00855, 0.01321] |
| Jerome | 12,288 | 1273.36 | 726.49 | 695.77 | 679.99 | 0.02294 [0.01552, 0.03082] | 0.01329 [0.00709, 0.01973] |
| Collins | 36,352 | 1171.26 | 619.02 | 589.08 | 579.43 | 0.01653 [0.01303, 0.02011] | 0.00934 [0.00539, 0.01333] |
| Gaskell | 34,304 | 1312.89 | 742.34 | 708.76 | 691.79 | 0.02423 [0.02085, 0.02747] | 0.01166 [0.00867, 0.01466] |

PPL exponentiates the mean seed NLL. Gains are in nats per subword. Paired 95% intervals resample meetings within a year or intact 4,096-token blocks within a book, with all three paired seeds kept together. They describe these trained seeds on held source units. The primary gate also requires **a positive gain in each paired seed**. The books give −0.00036, +0.04923 and +0.01312, so the pretraining gate fails despite positive means. Both FOMC panels meet all their criteria. [Held results and per-seed estimates](summary.json)

The 107,520 targets come from 16 extracted meeting texts and 162 intact book blocks. The meeting parser extracts paragraph text in source order and normalizes whitespace. The book parser removes Gutenberg front matter and footer, preserving the interior text. Exact overlap checks find no held 129-token window in the training or development material. Smaller shared phrases and near duplicates are possible. [Held source and audit](held-source.json) · [Federal Reserve minutes](https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm) · [Jerome](https://www.gutenberg.org/ebooks/308) · [Collins](https://www.gutenberg.org/ebooks/155) · [Gaskell](https://www.gutenberg.org/ebooks/4276)

![Learning curves, extra memory weight, and held gains with individual seed marks](../../../docs/demo/media/retained-joint.png)

## The effect of record identity survives the frozen intervention

Replacing the retained checkpoint's conditional emission with the independent second marginal keeps the decoder, gate, both old marginals and fresh read fixed. The substitution worsens score in every held cohort and every seed. In the seed with the negative pooled-book training comparison, identity still saves **0.01201** nats per subword within that checkpoint. Under the common independent read, that checkpoint loses **0.01237** to the separately trained independent checkpoint. The sum is the observed −0.00036 difference. The latter term includes all fitted changes shared by the substitute read, including the decoder and cache scalars. [Frozen and training decomposition](summary.json)

On validation, both extensions drop from roughly 5.8% mean extra mixture weight early in training. The retained branch then rises to about 4.9%, while the independent extension finishes around 4.6%. Among supported rows, the retained posterior's median cache probability is 0.95–0.97 on the minutes and 0.75–0.77 on books. The intervention shows that the stored pairing contributes to likelihood beyond these gate changes. The comparison isolates record identity with a shared lexical scorer.

When the correct next token exists only in a record ruled out by the first token, retaining identity raises loss by **1.82**, **2.01**, and **2.18** nats versus the frozen independent read in the two year panels and pooled books. The 95, 95 and 734 targets in this diagnosis are selected using the observed second token. The prediction rule itself uses only the prefix. If the final distribution mixes back a fraction $a>0$ of the same-gate independent prediction, it assigns at least $a$ times that prediction's probability to every token. Its excess log loss relative to independent is then at most $-\log a$ per token. Lean checks that bound and the corresponding fresh-cache bound. These guarantees apply to specified gates and backoff fractions. [Lean proof](RetentionRisk.lean) · [Axiom audit](lean-verification.txt)

## Verification and replay

The tape builders check 1,012 selected prefix queries against brute retrieval and future edits. Both stored values are checked against source positions. The CPU fixture checks causal logits, exact equality at unsupported positions and flow through all four active memory gradients. All six non-Bala HPG L4 tasks complete. Three fitting tasks run for 62–64 seconds each and three sealed held tasks for 8 seconds each. Local aggregation of the scored arrays repeats exactly. Held perplexities remain high at this budget. The study reports ordinary language modeling for this checkpoint scale. [HPG receipts](job-receipt.txt) · [CPU replay](cpu-replay.txt)

Use the pinned tokenizer and original OpenStax document inputs from the [prior subword experiment](../subword_occurrence_write/RESULT.md). Put the official calendar at `raw/calendar.htm`, the official minutes under their original filenames, and the books under `raw/308.txt`, `raw/155.txt`, and `raw/4276.txt`. Copy `PROTOCOL.md` to the fresh run directory. From this script directory run:

```sh
export PYTHONPATH=../subword_span_filter/modern:../subword_span_filter:../subword_occurrence_write:../subword_expert_cross
python train.py fixture
python materialize.py fit "$run" "$original_openstax" "$additional_openstax" "$tokenizer"
python materialize.py held "$run" "$original_openstax" "$additional_openstax" "$tokenizer"
for seed in 881431 881449 881461; do
  python train.py fit "$run" --seed "$seed" --device cuda
done
for seed in 881431 881449 881461; do
  python train.py held "$run" --seed "$seed" --device cuda
done
python aggregate.py "$run"
python plot.py "$run" "$run/retained-joint.png"
```

The held evaluator requires all three fit seals and verifies each checkpoint's hash. The public receipts identify the exact model files and aggregate scoring inputs.
