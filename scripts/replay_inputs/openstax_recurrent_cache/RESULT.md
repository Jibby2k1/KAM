# Long lexical memory transfers to two held textbooks

A 4,096-byte lexical cache improves over exposure-matched local counts
by **0.07549 [0.06905, 0.08178] nats per byte** on *American Government*
and **0.09021 [0.08119, 0.09952]** on *U.S. History*. A 128-byte cache
recovers only part of the gain. Shuffling the values attached to
distant records removes much of the long-cache benefit while leaving
the observed text unchanged.

The recurrent gate's initial advantage over the equally sized
stateless gate was 0.00631 and 0.00738 nats per byte. An independent
optimizer found better development solutions for both gates, and
the advantage fell to **0.00199** and **0.00207**. The refit stays
positive in both books and falls below the registered 0.005 practical
threshold. The strong result is the long-memory transfer.

![Held loss by book, causal controls, and a development gate trace](../../../docs/demo/media/openstax-recurrent-cache.png)

## Matched exposure and held books

The models train on prose from [Introduction to Sociology
3e](https://github.com/openstax/osbooks-introduction-sociology) and
[Psychology 2e](https://github.com/openstax/osbooks-psychology), with
four chapters per book reserved for development.
[American Government 4e](https://github.com/openstax/osbooks-american-government)
and [U.S. History](https://github.com/openstax/osbooks-us-history)
are held out as whole books. The [pinned source inventory](source-lock/)
and collection hierarchy fix chapter order. Extraction retains prose
paragraphs and excludes exercises, figures, captions, and lists.
Identical normalized paragraphs were removed. No identical scored
window crosses roles. The source books are OpenStax CC BY-NC-SA
4.0 works. This repository releases score artifacts and extraction
code, without the extracted books.

For each of three seeds, the neural decoder and suffix-count model
have the same **1,572,864 byte targets**. All cache arms reuse
their frozen base. Suffix depth and smoothing are chosen on
development. A cache record proposes one previously observed
continuation byte. The long and short versions use identical
candidate budgets and lexical ranking, then calibrate separately.
The long version can access 4,096 bytes of prior chapter text.
No model sees the scored byte until after it predicts.

| Held configuration | Government, 139,264 bytes | U.S. History, 262,144 bytes |
| --- | ---: | ---: |
| Plain neural decoder | 2.49432 | 2.52405 |
| Neural decoder with long cache | 1.84723 | 1.94887 |
| Suffix counts | 1.38923 | 1.53186 |
| Counts with 128-byte fixed-gate cache | 1.37979 | 1.52277 |
| Counts with 4,096-byte fixed-gate cache | 1.31374 | 1.44166 |
| Counts with stateless adaptive gate | 1.28705 | 1.41486 |
| Counts with recurrent adaptive gate | 1.28074 | 1.40748 |

The table reports **nats per byte** for the registered fits. The
plain decoder has two layers and 128-byte input windows. The
post-training cache extends known text access and is not a
parameter-matched claim against a longer-context decoder. Intervals
resample chapters within each fixed book and pair seeds. They
do not estimate variation over a population of books.

## What the memory uses

Long memory beats short memory by **0.06605 [0.06039, 0.07135]**
nats per byte on Government and **0.08112 [0.07375, 0.08880]**
on History. In a frozen sham, continuation values are permuted
only among records more than 128 bytes away. This preserves
candidate keys, score weights, the multiset of values, and
actual text. Exact far alignment improves loss by **0.05594
[0.05297, 0.05899]** and **0.06213 [0.05939, 0.06492]**
relative to that sham. The prefix fixture verifies 570 sampled
cache queries against exhaustive lookups and future-text
replacement. The causal retrieval benefit survives both
comparisons.

The recurrent gate uses a discounted trace of how much a fixed
quarter-cache mixture helped on bytes it has already observed.
After the next byte is revealed, it updates the trace to 90% of
the previous value plus 10% of the realized log-score gain.
The trace starts at zero for every 128-target window. The recurrent
and stateless gates use four fitted coefficients each. The
stateless gate substitutes current candidate agreement for the
trace. Candidate distributions are held fixed across these gate
comparisons.

The original fit's measured recurrent gains over the stateless gate
were **0.00631 [0.00538, 0.00714]** and **0.00738 [0.00615, 0.00869]**.
Three of the six adaptive fits reported optimizer warnings. The
post hoc convergence audit checked the gradients by finite differences
and reran both gates with SLSQP on the same development objective.
All six refits converged. The held gains shrink to **0.00199
[0.00122, 0.00276]** and **0.00207 [0.00127, 0.00290]**. Erasing the
refitted recurrent trace at frozen weights costs **0.01918
[0.01689, 0.02119]** and **0.01977 [0.01726, 0.02244]**. The gate
uses the trace. Its incremental advantage over a well-fitted
stateless gate is smaller than the registered practical threshold.
[Optimizer audit](optimizer-audit.json)

[Lean](Trace.lean) checks that identical later observations
shrink two scalar state trajectories' difference by exactly the
discount raised to the number of updates. With a discount of 0.9,
ten subsequent observations leave about 35% of the original gap.
The proof also checks sequential prefix extension. This is a statement
about the fixed trace update, not convergence of a learned decoder.
[Compiler and axiom audit](lean-verification.txt)

## Reproduce

The [protocol](PROTOCOL.md) freezes source roles, sampling, comparisons
and decisions. The [source manifest](source-lock/),
[extraction receipt](extraction-receipt.json) and
[cache tape receipt](cache-tape-receipt.json) record each stage's hash.
To reconstruct the raw inputs, copy `source-lock/*` to an empty data
folder, then run the following from this experiment directory.
Put the KAM repository on Python's import path for its decoder.

```sh
python capture.py /path/to/data
python extract.py /path/to/data /path/to/data/documents.json
python cache_tape.py /path/to/data/documents.json /path/to/data
python check_fixture.py /path/to/data
for seed in 881431 881449 881461; do python fit.py fit /path/to/data "$seed"; done
for seed in 881431 881449 881461; do python fit.py held /path/to/data "$seed"; done
python aggregate.py /path/to/data /tmp/openstax-summary.json
python optimizer_audit.py /path/to/data /tmp/openstax-optimizer.json
python plot.py summary.json trace-receipt.json optimizer-audit.json /tmp/openstax.png
```

The [scheduler receipt](job-receipt.txt) records three train and three
held tasks completed at 0:0 on UF DSI L4s, with no Bala reservations.
Local CPU replay of the frozen decoders matched every aggregate loss
to within 1.05e-8 nats per byte. Re-aggregating the released held
tallies gives the [registered summary](summary.json) byte for byte.
[CPU receipt](cpu-summary.json) · [Development trajectory](trace-receipt.json)
