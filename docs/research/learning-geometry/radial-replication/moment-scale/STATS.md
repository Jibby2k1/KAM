# Separate early and final tests

The two prespecified questions compare **both** against ordinary jointly on calibrated negative log likelihood and natural log rank for both scorers. Early benefit is assessed at 128 completed updates. Final benefit is assessed independently as a decision at 4,096 completed updates. The tests reuse the same fits and bootstrap draws. Durable benefit requires both decisions positive. Update 512 is descriptive of the intervening trajectory and cannot rescue either test. A positive early decision followed by an unresolved final one does not establish a significant decline.

Retain all six pairs at each checkpoint in this order. A positive score favors the second named arm.

- ordinary → both
- ordinary → m
- ordinary → v
- m → both
- v → both
- v → m

Subtract second from first for NLL and log rank. Reverse for accuracy and perform the difference using integer correct-token counts before normalization. Report absolute scores including reciprocal rank and perplexity from mean calibrated loss, all paired fit effects and margins by start and order. Report uncalibrated NLL and inverse temperature separately as diagnostics.

Give each report equal weight and each paired fit equal weight. Generate 50,000 paired Cartesian bootstrap draws using PCG64(54977). Draw all rows of six start indices, then all rows of four orders, then all rows of 1,024 report indices, each with replacement in row-major int64 order. Use the Cartesian product including multiplicities within each row and identical draws across all comparisons. Linear percentile endpoints at .025/108 and 1−.025/108 adjust for six contrasts × three checkpoints × two scorers × three metrics. The intervals are approximate given extreme percentiles, few training starts and orders, and potential dependence among RFC subjects.

As in the preceding history studies, a positive joint win requires both adjusted lower bounds strictly above zero, a mean NLL saving of at least .001 nats per target, and positive margins in both metrics for every order and at least five common starts. Reverse signs using upper bounds for a loss. Otherwise unresolved. Top-one accuracy requires its own signed interval, every order and five starts, with no magnitude floor. Accuracy does not determine joint success. Report single-component results as secondary, including whether both beats each single-component arm, without selecting another scale or endpoint.

All checkpoint comparisons are conditional on this corpus, architecture, optimizer and previously examined reports. No inference of source transfer, architecture superiority or general optimizer benefit is registered. After all tasks complete run python -B infer.py and then python -B decision.py.
