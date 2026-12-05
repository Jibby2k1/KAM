# Choosing the right dated mention in one paragraph

The fitted reader recovered both values on **63 of 127** TimeQA
pairs. Frozen QA got **46**, a paired gain of **13.39 percentage
points [7.03, 20.31]**. A local-year rule got **59**, leaving a
joint-reader gain of **3.15 [−3.97, 10.00]** points. Pooling the same
features independently across mentions got **64**. The joint reader
failed the frozen criterion requiring an advantage over both
references.

![Time swaps, year deletion and the geometry of candidate scores](../../../docs/demo/media/timeqa-mention-binding.png)

## Both answers are visible

[TimeQA](https://datasets-benchmarks-proceedings.neurips.cc/paper_files/paper/2021/hash/1f0e3dad99908345f7439f8ffabdffc4-Abstract-round2.html)
provides Wikipedia passages, two annotated time intervals and exact answer
locations. We kept pairs with distinct answers and nonoverlapping intervals
where both annotated locations occur in one original paragraph. The two
questions use the same paragraph and candidate values and differ only in
their interval. Original relation templates supply the wording when
available. We used 633 training, 125 calibration and 127 held pairs.
The held set contains 104 articles. Article titles and paragraph text
do not cross partitions. We excluded known title matches to GrowOVER,
WikiFactDiff and the earlier VitaminC reservations. Name matching cannot
resolve every alternate title. The comparison tests a
candidate-constrained selection task on a shared paragraph, with year
ranges interpreted at the precision of the source annotations.

The four-feature fitted score combines a frozen MiniLM QA span score,
two local-year measures, and a position term. For each candidate, joint
pooling selects the maximum combined score of a single occurrence.
Independent pooling takes the best semantic-and-position score and best
year score separately within the candidate, then adds them. It uses the
same fitted weights. Each method had a rejection margin selected on
development. Held counts include abstentions in the denominator.

| Reader | Both dates correct | Same value on both dates | Accepted reads | Correct value | Correct annotated occurrence |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen QA | 46/127 | 21/127 | 182/254 | 158 | 156 |
| Local years | 59/127 | 35/127 | 203/254 | 167 | 165 |
| Joint | 63/127 | 23/127 | 201/254 | 177 | 177 |
| Independent | 64/127 | 23/127 | 202/254 | 178 | 177 |

An occurrence counts as correct only at a source-annotated span, above
and beyond matching the answer string. Independent pooling has no
single occurrence responsible for its candidate score. In that row
the reported occurrence is the highest joint-scoring span within its
selected candidate. The local-year arm also made 36 wrong certifications
on 254 queries versus 24 for the joint and frozen QA arms. Its dev
calibration limit was 10% per attempt, and that rate rose to 14.17% on
the held set.

## Causal and geometric checks

We blanked standalone years or the same number of four-letter
non-answer words within the paragraph. Both interventions were
possible on 90 held pairs. With the original value kept as target,
the matched sham retained **42.22 [32.45, 52.25]** percentage points
more correct joint reads than year removal. Frozen QA also responded,
with **32.22 [22.16, 42.31]** points. The bootstrap resamples
whole articles. This tests the effect of the printed years while
leaving candidate names and the rest of the chronology visible.

The independent and joint scores agree exactly for one occurrence
per candidate. For two occurrences, suppose the first has the better
semantic score by two and the second has the better date score by
three. Independent pooling creates a surplus of two over the best
joint score, the smaller of the two gaps. [Lean](PoolGeometry.lean)
checks that identity, the general two-occurrence upper bound, and
equality when both cues share a maximizing occurrence. The
[axiom audit](lean-verification.txt) records standard axioms only.

Across all 254 held native queries, independent pooling altered
candidate scores on 11 queries. At the identical fitted cutoff it
changed one prediction, from a joint abstention to a correct answer.
That difference explains the independent arm's one additional
correct pair. The max-pooling discrepancy is real, and this dataset
rarely puts it near a decision boundary. The right panel plots the
two signed contributions to the joint margin, with positive scores
favoring the true value. The diagonal band is the rejection region.
These results concern local date cues at fixed candidate access.

## Replay

Use the [original TimeQA release](https://github.com/wenhuchen/Time-Sensitive-QA/tree/38b05989070c1168b2bef3d5a2656afeeba763dc)
with `annotated_train.json`, `annotated_dev.json`, `annotated_test.json`,
and `relations.json` in one input folder. The
[roster lock](roster-lock.json) reconstructs the exact input from those
files. [Source audit](source-audit.json) gives the eligibility counts.
The [frozen QA checkpoint](https://huggingface.co/deepset/minilm-uncased-squad2/tree/934656cdda79824eabf503ed56e15c01ddbdbe3f)
uses the same pinned MiniLM weights and tokenizer as the
[GrowOVER comparison](../growover_selective_read/RESULT.md).

```sh
python materialize.py /path/to/timeqa roster-lock.json /tmp/timeqa-panels.json
mkdir -p /tmp/timeqa-replay
python encode.py /tmp/timeqa-panels.json /path/to/timeqa/relations.json /path/to/minilm /tmp/timeqa-replay train
python encode.py /tmp/timeqa-panels.json /path/to/timeqa/relations.json /path/to/minilm /tmp/timeqa-replay dev
python evaluate.py fit /tmp/timeqa-replay
python encode.py /tmp/timeqa-panels.json /path/to/timeqa/relations.json /path/to/minilm /tmp/timeqa-replay test
python evaluate.py held /tmp/timeqa-replay
python plot.py results.json geometry.csv /tmp/timeqa-mention-binding.png
```

The [HiPerGator receipt](job-receipt.txt) records one UF DSI L4 and
exit 0:0. The [seal](seal.json) preceded held encoding. Local replay
of the frozen GPU tensors reproduced [the held receipt](results.json)
byte for byte. An independent [CPU encoding and fit](cpu-results.json)
matched every held count, paired interval and decision. The
[protocol](PROTOCOL.md) fixed the comparisons before both runs.
