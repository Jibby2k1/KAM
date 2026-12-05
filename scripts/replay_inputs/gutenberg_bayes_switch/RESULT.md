# Cache trust under a source shift

We froze the count and lexical cache predictors, all comparator parameters, and the two-state Bayesian correction from the [OpenStax experiment](../openstax_bayes_switch/RESULT.md). We then scored 1,395,328 ordinary next bytes across 207 chapters. Compared with the original textbooks, this panel shifts both publisher and writing genre. The sources are [Pride and Prejudice](https://www.gutenberg.org/ebooks/1342), [Moby Dick](https://www.gutenberg.org/ebooks/2701), and [Narrative of the Life of Frederick Douglass](https://www.gutenberg.org/ebooks/23). The [source receipt](source-receipt.json) records raw-text and prepared-window identities. No scored window matched one from the seven original books or another scored window in this panel. The [protocol](PROTOCOL.md) was fixed before held scoring.

| Held work | Scored bytes | Bayesian loss | Gain over stateless | Gain over recurrent |
| --- | ---: | ---: | ---: | ---: |
| Austen | 473,984 | 1.61210 | 0.01317 [0.01227, 0.01408] | 0.00833 [0.00776, 0.00890] |
| Melville | 832,512 | 1.80806 | 0.01231 [0.01129, 0.01340] | 0.00898 [0.00821, 0.00974] |
| Douglass | 88,832 | 1.54625 | 0.01538 [0.01433, 0.01641] | 0.00858 [0.00758, 0.00970] |

Loss and gains are in nats per byte. Positive gain favors the Bayesian gate. Intervals resample chapters within each work while keeping all three seeds paired. Every work clears the 0.005 threshold over both comparators, the lower intervals are positive, and the sign agrees across all seeds. The baseline gates were optimized on the previous source. They had no target-source calibration.

The fixed-prior, no-switch, and distant-value sham arms all give up predictive accuracy in every book. The corresponding increases in loss range from 0.0251–0.0343, 0.1129–0.1168, and 0.0739–0.0843 nats per byte, respectively. These interventions hold access to the prefix and the local expert fixed. The difference between the recurrent and Bayesian arms is a finite-window gate comparison with fixed memory experts. It does not estimate an end-to-end neural pretraining gain.

Across 32,703 seed-window traces, every adjacent step obeyed the contraction bound. After 64 observations the largest remaining gap was 0.000106 log-odds units and the largest gap in next-byte loss was 0.0000146 nats. The uniform mathematical bound at the same position was 0.00150 log-odds units.

![Frozen transfer and the decay of initial trust](../../../docs/demo/media/gutenberg-bayes-switch.png)

## Why trust forgets its starting point

Write the predictive log odds of trusting the cache-heavy expert as (s). After seeing a byte that the local and heavy experts respectively scored as (c>0) and (m>0), Bayes adds the evidence (ell=log(m/c)). Two initial states that see identical expert evidence move by the same amount at this stage. Their log-odds distance stays fixed until the transition.

Let (a) be the probability of entering the heavy state and (b) the probability of leaving it, with (0<a,b) and (a+b<1). For posterior odds (x=exp(s+ell)), the next predicted log odds are
[
F(s+ell)=lograc{a+(1-b)x}{(1-a)+bx}.
]
Differentiating in the log odds gives
[
F'(s+ell)=rac{(1-a)(1-b)-ab}{(1-b)b,x + ((1-a)(1-b)+ab) + a(1-a)/x}.
]
The two terms depending on (x) have product (a(1-a)b(1-b)), so their sum is smallest when they are equal. With (A=sqrt{(1-a)(1-b)}) and (B=sqrt{ab}), the maximum derivative is exactly (
ho=(A-B)/(A+B)). The mean-value theorem bounds the one-step log-odds distance by (
ho) times its previous value. The same proof applies even when the observed sequence has very large likelihood ratios, provided both compared runs use the same positive emissions at each byte. This is the two-state instance of the classical Hilbert-projective contraction coefficient. [Lemmens and Nussbaum, Theorem 4.1](https://arxiv.org/abs/1304.7921)

For the observed byte itself, the predicted log probability is (log(c+m e^s)-log(1+e^s)). Its derivative is the difference of two numbers in ([0,1]), so the change in per-byte loss is at most the log-odds distance. The frozen transitions (a=0.04,b=0.10) give (
hoapprox0.8726). Starting from 1% and 99% trust gives an initial gap of about 9.19 log-odds units and a worst-case gap below 0.001 after 67 observations. The stress replay changes only the initial trust. Distant lexical records stay accessible throughout, so the decay concerns **which expert to trust**, while the retrieval records can still contain older text.

[Lean](TrustContraction.lean) checks the denominator minimum, its attainment, the resulting slope bound, the invariance of the gap under common evidence, and iteration of the per-step bound. The calculus and reduction of the transition to that denominator are given above. The [axiom audit](lean-verification.txt) reports the standard listed axioms with no `sorryAx`. The guarantee covers shared emissions and a fixed transition map. For a gate whose evidence or transitions depend on its own hidden state, a separate argument is required.

## Reproduce

Use the original [OpenStax tape and freeze recipe](../openstax_bayes_switch/RESULT.md#reproduce), including prepared documents and tapes for both OpenStax experiments. Add the project root and those two replay directories to Python's import path, with the Bayesian replay directory before the recurrent-cache directory. From the root, point the command at a clean data directory with the three numbered UTF-8 text inputs from the source receipt. The downloader URLs use `https://www.gutenberg.org/cache/epub/ID/pgID.txt`. The replay verifies source SHA-256 values and checks that the old fit seal matches exactly.

```sh
export PYTHONPATH="$PWD:$PWD/scripts/replay_inputs/openstax_bayes_switch:$PWD/scripts/replay_inputs/openstax_recurrent_cache"
bundle=scripts/replay_inputs/gutenberg_bayes_switch
python "$bundle/transfer.py" tapes "$gutenberg" "$original_openstax" "$new_openstax"
for seed in 881431 881449 881461; do
  python "$bundle/transfer.py" score "$gutenberg" "$original_openstax" "$new_openstax" --seed "$seed"
done
python "$bundle/transfer.py" summary "$gutenberg" "$original_openstax" "$new_openstax"
python "$bundle/plot.py" "$gutenberg" /tmp/gutenberg-bayes-switch.png
```

The run used CPU and no new fitted parameters. A separate scoring replay from the sealed tapes reproduced the three seed receipts and summary byte for byte. The tape builder checked 2,070 retrieval and future-suffix cases against the slow reference before held evaluation. The likelihood replay checks a separate unnormalized forward recursion on 153 windows, with maximum discrepancy 6.3e-13 nats per window. The three publications are public domain in the United States. The replay artifacts carry aggregate scores and predictions derived from the source and omit the full prose.
