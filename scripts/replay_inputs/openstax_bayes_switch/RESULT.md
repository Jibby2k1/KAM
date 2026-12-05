# Bayesian cache trust transfers to three new books

The frozen Bayesian gate beats the converged recurrent and stateless
gates in all three new books. The gain over the converged recurrent
gate is **0.01023 nats per byte** in *Principles of Economics*,
**0.00995** in *Introduction to Philosophy*, and **0.00904** in the
*Writing Guide*. Each exceeds the registered 0.005 threshold. The
direction agrees in all three paired seeds.

![Held effects, state interventions and one causal cache trajectory](../../../docs/demo/media/openstax-bayes-switch.png)

## Compare gates with the same predictors

The three base fits and cache coefficients come from the
[previous OpenStax experiment](../openstax_recurrent_cache/RESULT.md).
The original development tape supplies independently converged
stateless and discounted recurrent gate baselines via SLSQP. Both
Bayes transition probabilities were chosen during the earlier
commissioning pilot and frozen before scoring these books.
Neither the source windows nor their labels enter training or
calibration. The predictors access the same causal byte prefixes
and record scores.

The independently authored held books are
[Principles of Economics 3e](https://github.com/openstax/osbooks-principles-economics-bundle/tree/cf93bf19bbbca7d1324c2d31af0e81740ae3e5f5),
[Introduction to Philosophy 2e](https://github.com/openstax/osbooks-introduction-philosophy/tree/a0dbb585086d0302a9e509c0aa50f2ef436c3613),
and the [Writing Guide](https://github.com/openstax/osbooks-writing-guide/tree/7312ec11c4d7f95f2dc0565f9c52393903a4f677).
All are OpenStax CC BY-NC-SA 4.0 books. The extraction uses ordered
publisher prose, removes duplicate normalized paragraphs, and
excludes unit orientation modules. No scored byte window overlaps
the previous four books or another held book. The
[source audit](source-receipt.json) and [tape receipt](tape-receipt.json)
record 66 chapters and 540,672 bytes across the three books.
The released study contains scores and code without the source prose.

| Held model | Economics · 278,528 bytes | Philosophy · 98,304 bytes | Writing · 163,840 bytes |
| --- | ---: | ---: | ---: |
| Suffix counts | 1.47316 | 1.43397 | 1.48227 |
| Counts and fixed long cache | 1.32789 | 1.33111 | 1.38516 |
| Converged stateless gate | 1.26232 | 1.28596 | 1.34883 |
| Converged discounted trace | 1.25027 | 1.28058 | 1.34291 |
| Bayesian switching | **1.24004** | **1.27064** | **1.33387** |
| Bayesian minus recurrent **gain** | 0.01023 [0.00938, 0.01114] | 0.00995 [0.00846, 0.01152] | 0.00904 [0.00815, 0.00991] |

Lower nats per byte indicate better prediction. Gains are the
comparison's loss minus the Bayesian loss. Intervals resample chapters
within each book and pair the three seed fits. They describe those
books and do not treat chapters as independent books.

## The update and what it contributes

Use two experts. The local expert predicts from suffix counts.
The cache-heavy expert mixes 25% local counts with 75% of the
prefix-cache distribution when a record is available. Before seeing
the next byte, the policy assigns a probability to the cache-heavy
expert and mixes the two predictions. After that byte is observed,
Bayes' rule multiplies each expert's weight by the probability it
assigned to the byte. A Markov transition then moves 4% of the local
expert's posterior mass toward the cache-heavy expert and 10% in
the other direction. The prior is stationary at **2/7**. Each
128-target window starts at that prior.

For example, if the local expert gives the observed byte 10% and
the heavy expert gives it 40%, the policy had assigned the byte
18.6% before seeing it. The heavy expert's trust rises from 28.6%
to 61.5% after the observation. The transition resets the next
prediction's trust to 56.9%, so the raw cache gets 42.7% weight if
it is available. The update uses only an already observed byte.

Holding trust at the stationary prior raises held loss by
**0.07567**, **0.05531**, and **0.04820** nats per byte in the book
order above. Updating trust without the switching transition
raises loss by **0.10145**, **0.09527**, and **0.09570**. This
comparison retains Bayesian updating and tests the role of continued
switching. Shuffling the continuation bytes of records over 128
bytes away raises loss by **0.11124**, **0.09120**, and **0.08719**.
The shuffled test keeps the observed text, cache keys, same
multiset of distant values, and expert rule fixed. The gate's
posterior can respond to the altered cache predictions.

## Formal scope

The exact mixture is a two-state instance of probabilistic
expert switching. It does not require the hidden state to represent a
real text regime. Its product of predictive probabilities equals
the total evidence after the final byte, divided by the initial
evidence mass. Because that evidence sums nonnegative path masses,
the mixture's cumulative log loss is at most the loss of any included
expert path plus the negative log of that path's prior weight.
[Lean](ExpertSwitch.lean) checks telescoping, transition bounds,
and the path-mass implication. This bound concerns the same two
experts and prior. It does not guarantee superiority over a different
predictor. [Compiler and axiom receipt](lean-verification.txt) ·
[Fixed-share connection](https://arxiv.org/abs/1008.4532)

## Replay

The [protocol](PROTOCOL.md) fixes the held comparison and the
[fit seal](fit-seal.json) identifies the training and development
tapes and the converged gate parameters. The [source lock](source-lock/)
has the Git blob identities for publisher inputs. Reconstruct the
previous book corpus and tapes using the [preceding recipe](../openstax_recurrent_cache/RESULT.md#reproduce).
Use this repository and `scripts/replay_inputs/openstax_recurrent_cache`
on Python's import path. Copy the files from `source-lock` into a
fresh data folder before capture.

```sh
python capture.py /path/to/fresh
python fresh_source.py /path/to/fresh /path/to/previous/documents.json /path/to/fresh/documents.json /path/to/fresh/source-receipt.json
python fresh_tape.py /path/to/fresh/documents.json /path/to/previous /path/to/fresh
python freeze.py /path/to/previous /path/to/fresh/fit-seal.json
for seed in 881431 881449 881461; do
  python evaluate.py /path/to/fresh /path/to/previous /path/to/fresh/fit-seal.json "$seed" "/path/to/fresh/held-$seed.json"
done
python aggregate.py /path/to/fresh /tmp/openstax-bayes-summary.json
python plot.py summary.json held-881431.json /tmp/openstax-bayes.png
```

The held comparisons ran on CPU with no new neural fitting. A second
evaluation reproduced every per-seed receipt and the [aggregate](summary.json)
byte for byte. Explicit enumeration agreed on all 16 paths of a
four-byte fixture. An independent log-domain forward pass agreed to
within 5.7e-13 nats per window on 153 held windows. The tape builder
checked 660 native-prefix retrieval cases against brute-force results
and changes to unseen bytes.
