# Distinct-dose Fisher comparison on 48 complementary MuSiQue questions

The complementary run physically distinguished the half and full score doses on all 48 questions. The dose-normalized Fisher slope fell at the full dose for all three arms. The paired intervals for changes in raw odd Fisher motion and for both direction-by-dose interactions included zero.

The study used the second fixed 48-question hash slice of the same 96-question MuSiQue project holdout. The source builder reconstructed the original 48 encoded prompts and verified that the complementary slice shared none. On one Llama 3 8B Instruct query head at layer 16, the experiment compared the leading modes from matched width-three affine and non-affine score subspaces with a key-energy residual. It used 256-token prompts, frozen keys, values and model suffix, and no support or answer labels. [Frozen dose comparison](PROTOCOL.md) · [Primary slice](../held_fisher/RESULT.md)

## Physical dose checks

On each question, all three arms used the same stock-weighted score RMS. Full RMS was the smaller of 0.125 and the RMS allowed by the 0.5 per-slot cap across the three directions. Half RMS was exactly half that value. The cap bound at the full dose on all 48 questions. The mean RMS was **0.017219** at half dose and **0.034438** at full dose.

For each arm and sign, the represented BF16 head writes and terminal logits differed between half and full dose on all 48 questions. Each signed intervention also changed both measurements from stock, and the two signs differed at each dose. Stock replay and prefix checks passed. The radial and dot-plus-key-energy implementations produced identical terminal logits after their centered scores agreed within \(3.91\times10^{-14}\). [Physical checks and aggregate receipt](assessment.safe.json)

## Terminal Fisher movement

For terminal logits \(z_+\) and \(z_-\) from the two signs, raw odd motion is the Fisher norm of \((z_+-z_-)/2\). This norm is the square root of the logit variance under the stock predictive distribution. The dose-normalized slope divides that motion by the issue RMS \(d\) on each question before averaging.

| Direction | Half slope | Full slope | Full minus half slope [95% interval] | Half raw motion | Full raw motion | Full minus half raw motion [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Affine | 1.25855 | 0.57188 | −0.68667 [−0.97415, −0.45344] | 0.01766 | 0.01648 | −0.00118 [−0.00415, +0.00179] |
| Non-affine | 1.10860 | 0.53648 | −0.57212 [−0.88145, −0.33909] | 0.01465 | 0.01546 | +0.00081 [−0.00171, +0.00340] |
| Key-energy residual | 1.07239 | 0.60123 | −0.47116 [−0.68478, −0.28406] | 0.01500 | 0.01683 | +0.00183 [−0.00100, +0.00467] |

| Slope contrast | Half [95% interval] | Full [95% interval] | Full minus half contrast [95% interval] |
| --- | ---: | ---: | ---: |
| Non-affine minus affine | −0.14995 [−0.34244, +0.04344] | −0.03540 [−0.11317, +0.04046] | +0.11455 [−0.11093, +0.34731] |
| Non-affine minus key-energy residual | +0.03621 [−0.20343, +0.29748] | −0.06474 [−0.17733, +0.04402] | −0.10095 [−0.38175, +0.16216] |

The dose interaction is the full-dose arm contrast minus its half-dose counterpart, paired within question. The observed fall in normalized slope concerns Fisher movement per unit of score edit. Raw odd movement changed little at these two doses, and its intervals include changes in both directions. The six between-arm contrasts, including the interactions, leave the direction-specific differences unresolved.

Intervals are pointwise 95% percentile intervals from 20,000 paired bootstrap resamples of whole questions. They describe variation across the complementary question sample for this checkpoint, site and intervention. The measurements concern finite terminal-logit sensitivity. Retrieval and answer accuracy were outside this label-free experiment. [Metric and resampling code](native_fisher_relative.py) · [HPG job 54008231](assessment.safe.json)
