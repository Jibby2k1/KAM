# A frozen lookup improved next-token predictions in historical prose

**Pass.** On the earliest eligible annual message to Congress for each of 28 US presidents, adding the longer suffix vote to a one-token vote reduced perplexity from 16.881 to 16.770. The composite cleared all three prespecified thresholds.

| Predictor | Loss in nats per token | Perplexity | Loss saved by composite in millinats per token [adjusted interval] |
|---|---:|---:|---:|
| Bare counts | 2.839162 | 17.101 | 19.55 [8.46, 31.04] |
| One-token lookup | 2.826177 | 16.881 | 6.56 [3.35, 10.12] |
| Rotated lookup | 2.833435 | 17.004 | 13.82 [9.82, 18.31] |
| Composite | 2.819613 | 16.770 | Reference |

![Loss savings and paired uncertainty](gain.png)

## What changed

Every arm used the same [frozen 2,214,231-byte order-two Witten–Bell predictor](../packed/README.md) and 2,046 usable word-boundary token IDs. The one-token lookup uses past continuations of the current token within the row. The composite gives half that vote to continuations tied for the longest matching suffix up to four tokens. Rotation moves the winning slots forward by half the candidate count rounded down, retaining the one-token half. All three lookups get zero mass without a match, 8% at length one and 30% otherwise. No fitting or tuning. Each prediction uses only the visible prefix.

## Selection and uncertainty

[Brian Weinstein’s collection](https://github.com/BrianWeinstein/state-of-the-union) attributes the historical transcripts to the American Presidency Project at UC Santa Barbara. We selected historical messages dated 1790–1929. No transcript text is distributed here. Snapshot SHA256 was `d52be61b925285da2b783308ddb3be8ac56132a5a5f710213bbd6e17c96aa24f`.

We took up to 24 consecutive nonoverlapping 512-byte prefix and 256-byte target windows from each president’s earliest message. Publisher and distribution host families were absent from the Web fit and held rosters. We excluded 1 of 665 windows for normalized 13-word overlap with previous Web material and 29 for overlap with earlier selections. No retained window shared a tested 13-word span or 32 visible tokens with the checked Web fit, held or JOSS rows or another retained window. The screen included the broader Web intake proposals. We scored labels 65–128 (zero-based) of the last 129 tokens of each remaining window, 635 × 64 = 40,640 labels. Independent prefix enumeration agreed throughout.

Twenty of 27 surname groups favored the composite over bare counts, 23 over the one-token lookup and 27 over rotation. Removing any single group left each total gain positive. The one-token comparator still uses suffix depth to set its vote share.

The test required all three lower bounds above 1 millinat per token. We paired arms across 48,000 bootstrap draws of 27 whole surname families, grouping both Adams presidents together, and divided by the sampled label count each time. PCG64 seed 83021, linear percentile tails .025/3 per contrast, approximate 95% simultaneous coverage. A separate multiplicity calculation verified the intervals.

This is one historical genre and a deterministic sample of message openings. Surnames approximate document families. Staff writers, shared conventions, quotations, repeated transcription and dependence over time can limit independence. Screening cannot establish unseen authorship across all Web text or exclude paraphrase. Depth two came from earlier diagnostics. The result concerns the fixed inference rule alone and supports no claim about learned mechanisms or neural superiority.

## Could neighboring administrations explain the gain?

A [post hoc dependence check](ERA_PLAN.md) kept repeated surnames together, then ordered the 27 groups by earliest message year. Removing any five consecutive groups still left gains of at least 14.36, 5.33 and 12.36 millinats per token against bare, one-token and rotated predictors. Against the one-token predictor, resampling blocks of three and five gave adjusted intervals of [3.36, 10.20] and [3.59, 9.82] millinats. All three chronological thirds had a positive point estimate. These checks do not establish independence. The calendar gaps vary and circular blocks can join the last and first groups.

[All sensitivity estimates](eras.json) · [Computation](eras.py)

## Check the result

The source was new to these KAM diagnostics. The local protocol and input digests were recorded before scoring. Their timestamps have no independent attestation. A second implementation reconstructed the 665 proposed windows, all exclusions and the sampled intervals. No additional fresh Web test tape was available when this panel was sealed.

* Protocol SHA256 `d8d412c6963a8b42e07d8b4c11784147459abc1f98c95b769ae8bf7379a1227f`
* Input manifest SHA256 `511e6b4d0b51deb324bf2de0fe856cc562584a641c2c5341603b4f1b783b7bdf`

[Aggregate scores](aggregate.json) · [Scoring](score.py) · [Count distribution](model.py) · [Lookup](lookup.py) · [Independent prefix check](prefix.py) · [Resampling](verify.py)

The scripts document computation on the private tape and grouped sums. Run [the release checks](../check_readers.py) to check the published score differences, thresholds and perplexities from aggregate values alone.
