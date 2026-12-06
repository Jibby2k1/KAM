# Can a frozen reader use records outside its input window?

This comparison leaves the decoder's ordinary 128-token input unchanged and gives a lexical cache different access to the past. The local inventory has 24 entries within the input. The full inventory uses the same capacity across 2,048 preceding tokens. The separated reader reserves six of 24 places and one quarter of its cache probability for distant records. Each method spends the same total cache weight on an active read. A sham replaces distant output values with observed tokens of the same broad class from a nearby position, while holding ages, depths and weights fixed. Native 512-token self-attention is an additional reference. Its paired 128-token control shares the same absolute positions. [Protocol and decisions](PROTOCOL.md)

The held corpus uses ten 2026 Commons debates and eight books. We choose the top-level debate with the most extracted spoken contribution bytes each day, excluding the omnibus question and procedural headers. The held audit found zero exact overlaps with its known project corpus checks. No raw transcript or book text is published with these results. [UK Parliament official archive](https://hansard.parliament.uk/) · [Publisher roster](held-roster.json) · [Source audit](sources.json)

## Held likelihood

The 2,048-token bank passes all four registered comparisons on **18,432 matched predictions**. Positive gain is lower negative log likelihood in nats per token. The paired 95% intervals resample the 18 source documents within their cohorts.

| Backbone | Held corpus | Distant bank vs. local bank | Distant bank vs. sham | Native 128 / local cache / distant cache / native 512 perplexity |
| --- | --- | ---: | ---: | ---: |
| DistilGPT-2 | Hansard | 0.064525 [0.044533, 0.095672] | 0.071133 [0.053386, 0.100270] | 35.877 / 35.876 / 33.634 / 31.695 |
| DistilGPT-2 | Books | 0.068332 [0.045388, 0.092524] | 0.071488 [0.051378, 0.094193] | 51.680 / 51.869 / 48.443 / 45.503 |
| GPT-Neo | Hansard | 0.056211 [0.040858, 0.081647] | 0.063882 [0.048927, 0.089087] | 31.241 / 31.360 / 29.646 / 26.958 |
| GPT-Neo | Books | 0.048132 [0.031427, 0.065721] | 0.051903 [0.035785, 0.068798] | 34.288 / 34.495 / 32.874 / 29.809 |

The same-capacity separated reader also improves over the local bank in each cell. It gains 0.04046–0.05840 nats/token, less than the pooled distant bank. The latter gains 0.07831 nats/token on Distil and 0.06381 on Neo from positions where only it has support. Existing hits and targets with neither hit offset part of that benefit. The full bank is active and misses the true token at 9,127 positions. Their average contribution to gain versus the local decoder without a cache is −0.01674 nats/token across the whole sample. [Paired estimates](results.json) · [Support and cost decomposition](support-mass-audit.json)

Native 512-token input still wins over the 128-token model with the 2,048-token cache by 0.05939–0.09784 nats/token. Adding the cache to native 512 yields another 0.01228–0.03287 nats/token. The position-aligned crop has much worse absolute loss than the native short input in both models. Changing only the short input’s absolute positions increases loss by 4.137 nats/token on Distil and 1.679 on Neo. We report this positional sensitivity separately and use the native comparison for the ordinary length result. [Native comparisons](native-contrasts.json)

## Evidence removal and capture cost

The separated reader’s gold-target distant edit affects 2,024 positions. Removing correct distant values costs **0.177–0.294 nats per edited token** across the two backbones and two source families. Returning those values restores the original probability exactly. A decoy edit changes no correct-token mass and has exactly zero effect. The decoy removes the same number of records and approximates the removed cache weight as closely as the valid alternatives permit. On average the targeted edit removes 0.159 of cache probability and the decoy moves 0.137. This isolates the lexical output map on the edited subset.

Native 512-token capture took 4.14 times as long as native 128 for Distil and 4.99 times as long for GPT-Neo in the paired GPU batches. This timing covers model probability capture and excludes tokenization and cache construction. The exact streaming audit measures lookup separately and gives no end-to-end latency claim. [Capture and causal data](results.json) · [Figure](../../../docs/demo/media/distant-read.png)

## Why coverage and likelihood can disagree

For one target, let $p$ be the local model's probability. Let $c_L$ and $c_D$ be the fractions of local and distant cache weight assigned to that target. Moving fraction $a$ of a cache with total weight $g$ from the local to the distant list changes the final probability by $ga(c_D-c_L)$. A new matching record can increase the probability when the local list has no support. Reserving mass for a weaker distant branch can reduce it on other targets.

An active cache that contains no correct token assigns $(1-g)p$ to the target. Its exact loss increase over the local decoder is $-\log(1-g)$, regardless of the scores assigned to incorrect records. At $g=0.03325$, that is about 0.0338 nats per unsupported token. Lean also checks that a normalized cache mixture cannot improve expected log likelihood when the local distribution already equals the true conditional law. The experiment estimates both beneficial support and dilution; the theorem does not assume either checkpoint has the true law. [Finite mixture proof](DistantRead.lean) · [Conditional log-score bound](CalibratedCache.lean) · [Axiom audit](lean-verification.txt) · [Calibration audit](calibrated-lean-verification.txt)

## Extra matches often stop after one token

The full bank finds the correct next token on 3,092 targets where the local bank misses. Within those cases 787 have a distant continuation that matches the next two tokens and 160 have a four-token match. Starting over with four-token support as the criterion yields 195 newly supported targets, including cases where the local bank matched the first token alone. A separate bank built only from evidence older than 512 tokens finds 2,703 next-token hits absent from the local bank. All earlier continuation pieces were observed before the target. These are finite availability counts; they do not measure whether the reader selects or uses the correct record. [Continuation audit](continuation-audit.json)

An exploratory partition by the deepest matching distant suffix uses features available before prediction. Four-token keys occur at 550 targets, 3.0% of the sample, and contribute roughly 21% of the pooled likelihood gain in both backbones. The largest mean gains occur when a deep distant key is available and the local inventory is empty. This suggests a useful feature for a later address study on fresh documents. [Per-document depth strata](depth-audit.json)

## A streaming implementation reproduces the inventory

An online dictionary updates only after each new token arrives and evicts committed records beyond the age bound. It reproduces all 16,384 tested queries across four source documents and four inventory types, including each token, age and depth. The largest observed queue is 2,048 records. The measured CPU index operations exclude tokenization, decoder inference, and full-system latency. [Streaming implementation](online_bank.py) · [Independent parity audit](online-audit.json)

## Replay

Rebuild the held tapes with `prepare_distant.py`, using the earlier token-fiber stage and its corpus dependencies. The held exact-match checks use the pinned byte-level tokenizer and compare the new windows with known experimental sources. The count model's training and dev documents are sealed separately. Run `count_distant.py fit "$run" "$run/COUNT_FIT.json"` before scoring, then produce the separately sealed `count-held.npz` using its `held` mode. The six capture tasks write the exact log scores for each native and aligned input. Run `score_distant.py "$run" "$run/results.json"` with the sealed checkpoint outputs and verify its digest. The score, count, inventory and capture code are separately hashed.
