# Discrete route attribution in the original TinyStories decoder

Ordinary FP32 native attention and forced FP32 MATH attention differed by 0.105968 in one of 64 validation views of archived T-KAM-F seed 71002. The other views stayed below 0.0000191. Both branches reproduced their own bare outputs and their unchanged route replay bitwise.

Only one of 24,576 memory routing cells changed membership or order. At memory block 2 and zero-based byte 106, one of the top four supports changed. The fourth-to-fifth separation was \(2.38419\times10^{-6}\) under the native branch and \(4.76837\times10^{-7}\) under MATH. The largest raw score difference was \(5.72205\times10^{-6}\) at that cell. Neither cutoff gap provides a strict certificate against independent errors of that size.

Issue the native IDs only at that cell and recompute their weights from the current MATH scores with the original temperature. The resulting maximum absolute error from ordinary native logits is **0.00001049**, down from **0.10596848**. The RMS falls from **0.00330773** to **0.00000214**. The all-original-MATH background and the live MATH routing background give the same result, with no added discordant cells. The maximum last-position logit discrepancy was already **0.00000525** and remains at that value. Every byte argmax stays fixed. The measured discontinuity affects an earlier position.

The intervention addresses one retrospective outlier under one model and one source role. It corroborates support membership as the route of amplification in that case. Other model and data claims need a separate test. The original E716 forced-MATH comparison still stopped its fidelity check and the later ordinary-native comparison uses an independently bitwise-verified path.

Joel RTX PRO 6000 job **53986553** completed. The first launcher, **53985862**, stopped before reading inputs because its validation worker path variable was missing. No adaptation or held inputs or next-byte labels were opened. [Prospective replay](PROSPECTIVE_E725.md) · [Pooled receipt](assessment.safe.json)
