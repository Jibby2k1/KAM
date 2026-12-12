# Did the decoder learn the lookup?

[Try the four edits](https://www.raulv.dev/KAM/binding.html) · [Why an external reader can pass](INTERPRETATION.md) · [The winning threshold](THRESHOLD.md) · [Training results](../responsibility/README.md) · [Protocol](PROTOCOL.md) · [Scores](AGG.json)

**The decoder solved zero complete quartets. The lookup solved all of them before training.** This is a result about a constructed rule on selected real prefixes. The rule supplies its own correct answer. To connect it to actual language prediction, we separately scored the original next token on unedited rows.

![Edited prefixes separate the fixed lookup from the decoder. On unedited text, the real lookup beats a swapped vote on the selected rows.](binding-results.png)

## What counts as a correct answer?

Suppose a prefix contains B A V and C A W, then ends with B A. A one-token predictor sees both continuations after A. A two-token match picks V. Exchanging V and W changes the right answer. Exchanging the two earlier cues B and C does too. Doing both takes us back to V. All four comparisons must be strictly correct for the quartet to pass.

The [selection procedure](SELECTION.md) keeps earlier A positions, their continuation histogram and the current suffix fixed. The long match always has depth two. Two nearby sham views exchange symbols two positions farther back and leave the match unchanged. All 14,622 views passed an independent check. The edits can change grammar. These are tokenizer symbols, frequently spaces or word fragments.

| Jointly trained dot decoder | Web | JOSS |
|---|---:|---:|
| Selected original rows | 811 from 362 hosts | 1,626 from 227 papers |
| Bare, complete quartets | 0% | 0% |
| Bare, individual decisions | 50.01% | 50.00% |
| One-token vote, complete quartets | 0% | 0% |
| Composite vote at initialization | 100% | 100% |
| Composite vote after 512 updates | 5,763 / 6,488 (88.83%) | 11,982 / 13,008 (92.11%) |
| If A is space | 100% on 657 rows | 100% on 1,380 rows |
| If A is another token | 41.15% on 154 rows | 47.87% on 246 rows |

The denominators at step 512 count paired seed and row combinations. Seeds reuse the same rows. Across all five checkpoints, both query types, and ordinary, one-token and composite training, the bare decoder and one-token vote never solved an entire quartet on either panel.

## Did training at least move the logits?

For fixed token identities V and W, call their log odds z. Index the original, value, cue and double edit by 0 to 3. Use 4 and 5 for sham and sham with the value exchange. The real interaction is D = (z₀−z₁−z₂+z₃)/4. The nearby sham is H = (z₀−z₁−z₄+z₅)/4. The corrected signal E = D−H cancels any contribution from the two shared views.

The primary bare Web change in E for jointly trained dot was **+0.000014 [−0.000063, +0.000117]** from initialization. The corresponding SiLU change was +0.000002 [−0.000101, +0.000147]. All 16 comparisons were unresolved by the registered rule. It required a lower bound above 0.01 log odds and at least seven favorable seeds. Intervals use 24,000 paired resamples of whole hosts and seeds, adjusted over the 16 contrasts. The clean interpretation is no detected meaningful behavioral response at this budget. This cannot rule out a latent representation or a different learning regime.

The final bare dot E was +0.000018 when the original match was earlier and +0.000010 when later. It was +0.000032 on nonspaces and +0.000037 on 443 Web rows where neither edit touched another A continuation. These slices are descriptive. The sham touched other A-slot assignments on 322 Web and 603 JOSS rows, compared with 79 and 115 for the cue swap. Their one-token distribution remained fixed. **Correction to the frozen protocol** — one of the 79 Web cue cases had a nonspace anchor. All other collateral cases had space anchors. No examples were replaced.

## Why 100% can fall during training

The decoder votes first. With 30% memory the final distribution is 0.70p + 0.15C + 0.15L. C is the empirical one-token law. L puts all its probability on the rule's choice. The [first certificate](MatchedSham.lean) proves that replacing half of C by this L increases both D and E relative to using C at the same memory share, even for an indifferent decoder. A positive interaction need not flip a choice.

The [second certificate](ReaderThreshold.lean) gives a sharper test. With fixed decoder preferences across edits and equal C mass on the two candidates, the decoder's probability gap must be **strictly below 3/14** for all four decisions to follow the rule. Above this gap, at least one orientation loses. More generally the most resistant view sets the required memory share.

In a [post hoc test](COMPETITION.md), replacing each decoder's four forecasts by their mean removed its edit-specific response. The same 725 Web and 1,026 JOSS failures remained, with no additional failures. This control uses several views and is unavailable at inference. A much weaker control using only smoothed training frequencies retained 722 and 1,026 of the original failures but introduced 62 and 150 more. Uniform decoder probabilities removed every failure. A stable token preference is sufficient to reproduce the pattern. This says little about how the preference was learned. [Full threshold results](competition.json)

There are two different ways space matters. When the repeated **anchor** A was a space, all composite dot quartets passed. When a **candidate** V or W was a space, it could attract a strong decoder preference. A candidate was a space in 722 of 725 Web failures and all 1,026 JOSS failures. The selected set cannot support a claim about semantic binding.

## Does the lookup help in ordinary text?

A [separate exploratory calculation](NATURAL.md) used only the original prefix and its actual next token. On Web that token was V in 136 rows, W in 21, and neither in 654. On JOSS the counts were 227, 26 and 1,373. The two interventions below leave every other token's probability untouched. Their effect is exactly zero outside the pair. Positive numbers are millinats saved **per selected original row** by the named change.

| Intervention at identical decoder state | Web | JOSS |
|---|---:|---:|
| Put the long-match vote on V instead of W | +148.22 [101.78, 196.38] | +154.60 [124.91, 185.79] |
| When W leads, transfer just enough from W to V to tie | +3.63 [−0.65, 8.48] | +5.57 [2.61, 8.97] |

The first comparison tests alignment against a deliberately swapped vote. The second asks whether a preference that resists the constructed rule should be weakened. It touched just 21 distinct Web and 43 JOSS originals in at least one seed. Only 14 Web rows across 14 hosts and 25 JOSS rows across 21 papers changed the realized loss. Every one had a space candidate. The Web interval includes zero. These are nominal 95% intervals over 10,000 paired seed and whole-source resamples on previously opened data. They describe a selected subset, with no tuning of the reader. [Full natural outcomes](natural.json)

## What if training explicitly rewards the four reversals?

[Direct balanced supervision](../supervision/REPORT.md) reduced the auxiliary pair loss by shrinking preferences. The two-seed pilot still found zero complete quartets even on supervised prefixes, and the ordinary prediction loss went up. Both query forms learned a simplified fixed-position control.

## Verification

All nine single-GPU replays succeeded. At each checkpoint parameter and optimizer digests matched the [original study](../responsibility/README.md) in 240 comparisons across 48 fits at five checkpoints, plus 30 comparisons in the technical repeat. The fits share eight seeds. Both repeated arrays were identical. An independent implementation reproduced the measured contrasts, gates and intervals. Training and probe code use the original full vocabulary to normalize before mixing.

[Probe](binding.py) · [Fixture](check.py) · [Paired analysis](reduce.py) · [Preference control](compete.py) · [Unedited labels](natural.py) · [Figure script](plot.py) · [Aggregate checks](../verify.py)

The figure rebuilds with NumPy and Matplotlib from the published aggregates. The research scripts show the original private layout and require the original tapes, checkpoint records or per-row probabilities. No natural text or per-example predictions are distributed.
