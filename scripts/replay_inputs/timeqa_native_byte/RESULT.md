# Visible years did not improve ordinary next-byte prediction

On **368,384 held bytes** from 121 articles, a lexical cache lowered
the trained decoder's loss from **2.53172 to 1.94924 nats per byte**.
Matching visible years gave **1.94939**, a paired gain of
**−0.00015 [−0.00023, −0.00007]** versus lexical caching. All three
fits assigned exactly zero weight to year agreement. The date arm
failed the registered criterion. A matched-exposure five-byte count
reference reached **1.55162 nats per byte**, the best held score
among the tested methods.

![Held byte loss, training curves, and causal date-dose diagnostics](../../../docs/demo/media/timeqa-native-byte.png)

## Matched training and causal access

The source is the [pinned TimeQA release](https://github.com/wenhuchen/Time-Sensitive-QA/tree/38b05989070c1168b2bef3d5a2656afeeba763dc).
Training uses released article text from the weakly annotated partition.
Calibration and test use different human-release articles and exclude
titles previously used in the TimeQA retrieval panels. No normalized
paragraph of at least 100 characters is shared across these splits,
and no scored 129-byte window is shared. This is a new article split
within the same source family. The input is the release's paragraph
format, including its spacing, joined by line feeds. No questions,
candidate names or annotated answer offsets are used in training,
cache construction, calibration, or held scoring.

For each of three seeds, one 37,600-parameter causal decoder learns
from **2,097,152** next-byte targets. The comparisons reuse the exact
same frozen decoder logits within each seed. The decoder sees up
to 128 bytes. Both caches can supplement it using previously seen
continuations from up to 4,096 bytes of the same article. Older
matches are chosen by the length and recency of a shared byte suffix.
The two cache fits use the same four-parameter budget. The blind
cache includes a length-by-recency term. The date cache uses
exact agreement with the last visible four-digit year instead.
The date tag resets by paragraph and activates only after its right
delimiter is visible. A brute-force audit verified all cache fields
on 560 native targets, including stability under future-byte edits.

| Held text | Bytes | Decoder | Lexical cache | Date cache | Five-byte counts |
| --- | ---: | ---: | ---: | ---: | ---: |
| All selected windows | 368,384 | 2.53172 | 1.94924 | 1.94939 | 1.55162 |
| Conflicting visible dates and continuations | 30,347 | 2.70678 | 2.09520 | 2.09557 | 1.79868 |

Scores are nats per byte. On all bytes, perplexity per byte is 12.575
for the decoder and 7.023 for lexical caching. The lexical improvement
is 0.58248 [0.55747, 0.60840] nats per byte. Part of this comparison
is access to a longer visible prefix, a difference shared by both cache
arms. The count reference was run after the primary comparison. For each
seed it uses the same 2,097,152 training targets and selects context
depth and smoothing on calibration. Every seed selected a five-byte
context. It uses a different representation and storage budget.

## Why the zero weight matters

With the learned weight at zero, removing or shuffling date agreement
leaves predictions exactly unchanged. That confirms the fitted path is
inactive. A separate frozen-dose diagnostic tests whether a positive
weight would have helped. Doubling matching-date record weights on
the 30,347 bytes with different dated alternatives **raises** loss
by **0.00744 [0.00608, 0.00873]** nats per byte. Doubling weights after
reassigning date matches among the same known-date records raises
loss by 0.00315. Genuine date alignment therefore fares worse than
this shuffled control at that dose. Halving matching-date weights
also raises loss, by 0.00199 nats per byte.

A label-aware choice of doubling, halving, or doing nothing reduces
loss by 0.04166 nats per byte on conflict cases and 0.00420 across all
held bytes. It chooses after observing the true next byte. Even that
choice among the three tested actions falls short of the primary
0.005 whole-text improvement target. This provides a scoped
opportunity estimate for adapting these doses, not a ceiling on
other date representations or prediction architectures.

An upweight helps only when the date-matching records devote a
greater fraction of their mass to the correct byte than the other
records do. [Lean](DateMass.lean) checks that equivalence and that
a fixed positive mixture with the decoder preserves the ordering.
[Compiler and axiom audit](lean-verification.txt) records the three
theorems. All held intervals resample articles with seeds paired.

## Reconstruction and receipts

The [roster lock](roster-lock.json) verifies and reconstructs the
native input from `annotated_train.json`, `human_annotated_train.json`,
and `human_annotated_test.json`. The [source and split audit](source-audit.json),
[tape receipt](tape-receipt.json), and [prefix audit](prefix-audit.json)
document the inputs. Use the repository on Python's import path to use
its existing `ModernDecoder` implementation.

```sh
python materialize.py /path/to/timeqa roster-lock.json /tmp/timeqa-documents.json
mkdir -p /tmp/timeqa-byte
python tape.py /tmp/timeqa-documents.json /tmp/timeqa-byte
python reference.py /tmp/timeqa-documents.json /tmp/timeqa-byte/prefix-audit.json
for seed in 881431 881449 881461; do python native.py fit /tmp/timeqa-byte "$seed"; done
for seed in 881431 881449 881461; do python native.py held /tmp/timeqa-byte "$seed"; done
python aggregate.py /tmp/timeqa-byte /tmp/timeqa-byte/summary.json
```

[HiPerGator accounting](job-receipt.txt) verifies all six fitted and
held tasks completed at 0:0 on UF DSI L4s. No Bala reservations were
used. The ordered documents, all three tapes, and the GPU receipt
aggregation reproduced byte for byte. Local CPU inference with the
same frozen checkpoints matches every aggregate arm loss within
1.14e-8 nats per byte. [Primary summary](summary.json) ·
[CPU replay](cpu-summary.json) · [Dose diagnostic](dose-audit.json) ·
[Count baseline](count-control.json) · [Frozen protocol](PROTOCOL.md)
