# What if we knew the best blend in advance?

A reader sees a familiar context. Should it use a direct copy gate or first estimate how often the vote is right? We tried learning a fixed compromise. The simplest useful question turned out to be whether **any** fixed compromise could beat a gate with access to the decoder’s confidence.

![Constant mixture curves](../../../demo/ceiling.png)

## What we measured

We used previously examined FineWeb and C4 panels in both directions. Each has 768 separate documents with four windows per document. The sealed rosters contain no repeated host IDs or normalized content digests across the two panels. This is an exploratory calibration comparison. Neither chronological isolation nor absence of all pretraining contamination is established.

Using the [unanimous vote rule](../copy-optimum/README.md), let b be the base vote probability, d the probability after applying the direct gate with 94 inputs, and z the larger of b and an estimated hit probability from 96 inputs. The extra two features are the decoder probability of the voted byte and its logarithm. Mix d and z with a constant weight between zero and one. The main reference uses all 96 inputs to learn the direct copy weight by log score.

For each source, sort the documents by their normalized SHA256 content digest. Fit the two forecasts on the first 614 and select the blend by minimizing log loss on the remaining 154. Use fixed logistic fits from the earlier study. Compare against the direct gates trained on 614 or all 768 documents, an intercept shift on the direct copy logit and a shuffled reliability control within base confidence deciles. Solve the convex blend by endpoint derivatives and bisection. Check derivatives numerically and compare with a 1,001-point grid. Use three paired seeds 8711–8713 and the same Witten–Bell controls. The 12 raw decoder replays per array matched their saved parameter hashes.

## Results

Positive numbers save millibits per **all target bytes** over the full 96-input gate. The first column of scores is the learned blend. The remaining columns are averages of separate hindsight optima per seed, first using the same 614-document forecasts and then refitting both endpoints on all 768 documents. These optima use outcomes and cannot be deployed. The equal-data check followed the primary failure.

| Fit → score | Encoding | Attention | Learned [95%] | Best at 614 | Best at 768 |
|---|---|---|---:|---:|---:|
| FineWeb → C4 | Original | Dot | -0.126 [-0.220, -0.032] | -0.111 | -0.056 |
| C4 → FineWeb | Original | Dot | -0.244 [-0.328, -0.161] | -0.195 | -0.054 |
| FineWeb → C4 | Original | Radial | -0.124 [-0.219, -0.027] | -0.103 | -0.048 |
| C4 → FineWeb | Original | Radial | -0.242 [-0.328, -0.160] | -0.198 | -0.057 |
| FineWeb → C4 | Free | Dot | -0.191 [-0.318, -0.081] | -0.189 | +0.013 |
| C4 → FineWeb | Free | Dot | -0.266 [-0.370, -0.158] | -0.196 | -0.080 |
| FineWeb → C4 | Free | Radial | -0.192 [-0.319, -0.082] | -0.189 | +0.012 |
| C4 → FineWeb | Free | Radial | -0.270 [-0.373, -0.162] | -0.197 | -0.080 |

FineWeb has 423,342 scored bytes and 33,808 original or 21,770 free-merge unanimous votes. C4 has 412,434 bytes and 31,895 or 20,456 votes. Only unanimous cases change. Intervals are nominal paired percentile intervals over 16,000 document resamples conditional on the fitted seeds. They do not cover model selection or variation over future training runs.

All eight learned neural comparisons beat the 614-document direct gate without confidence on average. All eight lost to the full 96-input gate. The planned rule required a positive lower limit against every control in every neural comparison. It failed. Even the hindsight ceiling was negative in all 24 neural seed comparisons at 614 documents. Refitting both forecasts on all documents left 18 of 24 below zero. The other six gained at most 0.016 millibits per byte. Count ceilings were positive in three of four equal-data cells, though the learned count blend lost to the full gate on all four means. The geometry here limits this fixed combination of forecasts. It says little about other representations or input-dependent corrections.

## Why we can rule out every constant weight

Let h and t be the probabilities the two forecasts assigned to the observed binary outcome, either a vote hit or a miss. For any reference probability x > 0 and any positive mixture q, concavity gives log(q) − log(x) ≤ (q − x)/x. For a fixed weight the right side sums to a weighted average of two numbers. Its maximum is bounded by the larger one.

    qᵢ = (1 − a) hᵢ + a tᵢ
    Σ log(qᵢ / xᵢ) ≤ max(Σ (hᵢ − xᵢ)/xᵢ, Σ (tᵢ − xᵢ)/xᵢ)

Use the numerical optimum as x. Add its measured gain over the reference gate and divide the bound by target bytes times ln 2. The extra slack was below 1e−10 bits per byte. [Lean](BlendBound.lean) verifies the real-number inequality for finite sums. The recorded probabilities and numerical evaluations are empirical. The [axiom audit](BlendBound.audit) covers both statements.

[Neural scores](neural.json) · [Count scores](count.json) · [Initial ceilings](oracle.json) · [Equal-data curves](parity.json) · [Aggregate checks](check.py)
