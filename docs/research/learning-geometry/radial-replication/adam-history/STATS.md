# Does donated Adam history still help after 4,096 updates?

Use the six new starts 54901–54906, four new orders and both dot and radial scorers. Pair the ordinary recipients of three donor histories within every start and order. Use the same training batches up to update 32 for the donors as specified in PLAN.md. Only the source of the two Adam moments changes. All recipients start the continuation from the same ordinary parameters and continue with ordinary cross-entropy. Evaluate the standalone neural predictor with development calibration at 128, 512, 1,024, 2,048 and 4,096 completed recipient updates. Each of the 1,024 opened RFC reports contributes 150 targets and has equal weight.

## Effects and signs

For every checkpoint and scorer compare all three pairs on calibrated NLL in nats per target, natural log rank and top-one accuracy as a fraction. Compute paired differences within each start, order and report. Subtract the second policy from the first for losses and reverse for accuracy. Use correct-token counts for all accuracy reductions before converting back to fractions. **Positive favors the second history.** This savings convention reverses the earlier exploratory cost signs.

| Label | Meaning of positive |
|---|---|
| ordinary-direct | Direct history beats ordinary history |
| displaced-direct | Direct history beats the control with weights rolled across batch windows |
| ordinary-displaced | Displaced history beats ordinary history |

Report all component scores including reciprocal rank and perplexity from mean calibrated NLL. Accuracy uses the raw fraction in score tables and a signed gain in contrast tables. The policy labels ordinary, direct and displaced refer only to the donor histories.

## Paired inference

Use 50,000 paired Cartesian bootstrap replicates with PCG64(54977). Draw all rows of six start indices, then all rows of four order indices, then all rows of 1,024 document indices, each with replacement in row-major int64 order. Cross the three lists in each replicate, keeping multiplicities. Reuse draws across all checkpoints, policies, scorers and metrics. Use linear percentile limits at 0.025/90 and 1−0.025/90 for one Bonferroni family of three policy pairs × five checkpoints × two scorers × three metrics.

A positive joint decision requires both NLL and log rank adjusted lower limits strictly above zero, a mean NLL saving of at least 0.001 nats per target, positive effects on both metrics in every marginal order and at least five common marginal starts. Reverse signs and use upper limits for a negative decision. Otherwise unresolved. Decide accuracy independently with a strictly signed adjusted interval and matching signs in every order and at least five starts. Accuracy never determines joint success.

**Primary success** requires positive ordinary-direct and displaced-direct joint decisions at update 4,096 in both scorers. **Secondary early replication** requires positive ordinary-direct joint decisions at update 128 in both scorers. Separately report whether direct also beats displaced at 128 in both scorers. Report individual intermediate tests without selecting a checkpoint. No early result rescues a failed primary decision. No contrast between checkpoints has been registered. A positive early result followed by an unresolved final result alone cannot establish disappearance or a statistically reliable decline.

## Scope and output

This is a replication with new fits on an opened source, conditional on the corpus, schedule, donor choices and development calibration. Related reports may limit uncertainty estimates. The 24 combinations per scorer share starts and orders. The displaced donor changes the weight-to-target pairing and can follow a distinct trajectory. A comparison with it cannot isolate a single causal pathway inside Adam. Each arm spends an additional 32 donor steps. Comparisons do not establish superiority to a compute-matched longer ordinary run or transfer to a new source.

Run `python -B infer.py` to write tests, scores, cells, contrasts and margins CSV files. Then run `python -B decision.py`. Both accept `--self-test` without accessing outcomes.
