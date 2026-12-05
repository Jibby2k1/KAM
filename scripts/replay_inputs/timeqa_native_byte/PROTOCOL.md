# Prefix-only date memory and ordinary next-byte loss

Fit three matched causal next-byte decoders from scratch on the weak
TimeQA article text. Use human-release articles for calibration and
held scoring, with no title sharing across splits, no shared normalized
paragraph of at least 100 characters across splits, and no prior TimeQA
retrieval-panel titles in calibration or test. Retain the released
paragraph text and join paragraphs by a line feed. Do not consume
questions, gold values or annotation offsets. Sample up to 24 disjoint
128-target windows per calibration and test article before looking at
cache coverage. Hold the decoder exposure and logits fixed within each
seed across cache arms. Base inputs use at most 128 bytes. Candidate
memory sees up to 4,096 preceding bytes of the same article for every
cache arm, including bytes before the scored window.

## Prefix memory and controls

At a target byte, use a previously observed suffix of length two to six
to locate older continuations. Only visible continuation bytes may
enter the memory. Keep at most 12 distinct offsets, in longest-match
then recency order. A date tag is the latest complete standalone year
within the preceding 144 bytes of its paragraph. The right delimiter
must already be visible. Dates and all proposed bytes are computed from
the prefix only. Compare memory-free, blind lexical cache and
date-conditioned cache. Match four fitted coefficients between the two
caches. They learn lexical strength, recency, interpolation and an extra
coefficient. The blind extra is a lexical-length-by-recency interaction.
The dated extra rewards exact visible year agreement. Optimize proper
next-byte score on dev and use the frozen coefficients for all test rows.
For a matched intervention rotate date-match features among records with
known dates, preserving the set of records, bytes and visible date
agreement counts. Also mask the date feature at frozen parameters.
Train every base on 2,097,152 targets with the same optimizer schedule.

Report full-vocabulary held NLL on every sampled target first and
report metadata-active, conflicting-date targets separately. A
conflicting-date target has at least one dated cache record matching
the visible query year, another with a different year and different
proposed continuation, and no target-based filter. Resample articles
with fixed paired seeds. Advance a date feature if it improves full
held loss by at least 0.005 nats/byte over the blind cache, with a 95%
paired interval above zero and a positive gain in every seed. A frozen
date-sham effect on the conflict panel must also favor genuine
alignment. Robust standard libraries may be used at all stages.
This is a test of a causal prediction cache on natural text, with a
small trained backbone and byte denominators.
