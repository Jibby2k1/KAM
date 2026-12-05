# Whole-article date cues change scores more often than decisions

On the 56 held TimeQA pairs with separate dated mentions, joint pooling
got both dates right on **47**, compared with **46** for independent
pooling of the same scores and **49** for local-year scoring. The paired
joint-minus-independent difference was **+1.79 percentage points
[−3.70, +8.77]**, below the registered 5-point improvement criterion.
Using the joint cutoff for both gives **48/56** to independent pooling
and a difference of **−1.79 [−8.16, +3.77]** points.

![Whole-article coverage, date swaps, and changes in the decision margin](../../../docs/demo/media/timeqa-whole-article.png)

## Natural repeated mentions

The source is the [original TimeQA release](https://github.com/wenhuchen/Time-Sensitive-QA/tree/38b05989070c1168b2bef3d5a2656afeeba763dc).
We used 1,682 training, 358 calibration, and 381 held pairs in their
official partitions. We excluded all article titles previously used in
the [same-paragraph experiment](../timeqa_mention_binding/RESULT.md) and
checked the prior exact-title exclusions. The held split represents 268
articles and contains 2,793 candidate windows. The 56-pair subset
contains 49 articles. A pair qualifies for that subset when each
annotated answer has a nearby year overlapping its query interval
and at least one candidate occurs in two separate windows with disjoint
year evidence. This criterion measures an opportunity for conflict.
It does not verify that every nearby date modifies the candidate.

The two time questions share the same article and supplied answer
choices. Each exact candidate occurrence produces a window with at
most 220 characters of context on each side. The frozen QA reference
sees the time question and this unmodified window. In the fitted
reader, a separate MiniLM pass scores the subject–relation question
with dates masked in the window, protecting the answer text if it
contains a year. That score stays constant across both questions.
Temporal features use year proximity and interval overlap within
70 characters of the same mention. The fitted score includes an
article-position term and learns four weights. The two pooling
rules share those weights and differ in how they combine occurrences.
Each arm's cutoff was frozen before held encoding.

| Reader | Both correct, all 381 | Wrong reads out of 762 | Both correct, repeated dated 56 |
| --- | ---: | ---: | ---: |
| Frozen QA | 177 | 90 | 28 |
| Local years | 201 | 107 | 49 |
| Joint date and meaning | 202 | 87 | 47 |
| Independent pooling | 197 | 83 | 46 |
| Independent, joint cutoff | 203 | 92 | 48 |
| Annotated addresses supplied | 150 | 83 | 49 |

The joint arm selected a correct value on 559 of 762 queries and a
source-annotated answer span on 392. The span count uses the
release's offsets. It does not imply that every other mention of a
correct value is unsupported. The annotated-address arm retains the
union of the source's mentions for the two endpoints and does not
say which endpoint applies to the question. On the enriched subset
it gives 49/56. Across all held pairs it falls to 150/381. A post hoc
common-cutoff comparison gives 156/381, and forcing all choices
gives 191/381 versus 241/381 for unrestricted joint pooling. The
drop is therefore not solely due to the oracle arm's separate
cutoff. Restricting addresses removes useful evidence for this
particular date readout and fails as an upper bound.
[Cutoff diagnostic](address-diagnostic.json)

## Holding the date scores fixed while moving their locations

With frozen weights and the same cutoff, separately maximizing the
two cues changes the score vector on 414 of 762 queries and changes
19 decisions. For a direct test, we exchanged the date feature
vectors of an annotated and an unannotated occurrence of the same
candidate. Each candidate retains the same date and semantic score
marginals. This leaves independent pooling exactly invariant.
The joint arm changed 11 of 190 decisions on the 95 eligible
targeted pairs. Its correct-read drop was **−0.53 [−3.57, +2.55]**
points. On the 31 pairs allowing the structural sham, swapping two
non-annotated cue windows changed zero decisions. The paired excess
drop from targeted swapping was **0.00 [−4.84, +4.84]** points.
Intervals resample articles. The swaps manipulate a frozen feature
representation. They do not create a new verified historical answer.

Suppose two occurrences have semantic scores 4 and 2 and time
scores 3 and 0. When the high scores align, the joint maximum is 7.
Swapping just the date scores gives a joint maximum of 5.
Independent pooling returns 7 in both cases. The loss of 2 is the
smaller of the semantic gap (2) and the date gap (3). A competitor
with score 6 wins only after the swap. [Lean](TemporalSwap.lean)
checks the gap, invariance and ranking reversal. The right panel
shows that many real swaps move a score too little to cross any
decision boundary. [Compiler and axiom audit](lean-verification.txt)

## Reproduce

The [protocol](PROTOCOL.md) fixed the holdout and comparisons.
The [roster lock](roster-lock.json) reconstructs the article windows
from original `annotated_{train,dev,test}.json` and `relations.json`.
The [source audit](source-audit.json) gives enriched denominators.
Use the same frozen [MiniLM weights and tokenizer](https://huggingface.co/deepset/minilm-uncased-squad2/tree/934656cdda79824eabf503ed56e15c01ddbdbe3f)
as the earlier TimeQA comparison.

```sh
python materialize.py /path/to/timeqa roster-lock.json /tmp/timeqa-whole-panels.json
mkdir -p /tmp/timeqa-whole
python encode.py /tmp/timeqa-whole-panels.json /path/to/timeqa/relations.json /path/to/minilm /tmp/timeqa-whole train
python encode.py /tmp/timeqa-whole-panels.json /path/to/timeqa/relations.json /path/to/minilm /tmp/timeqa-whole dev
python evaluate.py fit /tmp/timeqa-whole
python encode.py /tmp/timeqa-whole-panels.json /path/to/timeqa/relations.json /path/to/minilm /tmp/timeqa-whole test
python evaluate.py held /tmp/timeqa-whole
python plot.py results.json geometry.csv /tmp/timeqa-whole-article.png
```

The [HPG receipt](job-receipt.txt) records one UF DSI L4 and exit
0:0. The [fit seal](seal.json) preceded held encoding. A CPU replay
from the same GPU-encoded features reproduced the [result](results.json)
byte for byte. Source reconstruction also reproduced its ordered
manifest byte for byte.
