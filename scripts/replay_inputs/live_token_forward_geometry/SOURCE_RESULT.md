# The conservative HotpotQA source has 65 native linked questions

The two pinned publisher train shards contain **3,794** hard bridge questions with no known ID or raw context title collision. The original selection rules keep **1,227** of those before tokenization. Only **65** have a native linked distractor. The proposed balanced panel needs 96 linked and 96 unlinked families. This source lane closes before rendering or inference. [Frozen source rules](SOURCE_PROTOCOL.md)

| Step | Questions remaining |
| --- | ---: |
| Hard bridge question with no known ID or raw context title collision | 3,794 |
| Non-binary answer and two valid annotated support documents | 3,787 |
| Answer names exactly one supported endpoint | 3,193 |
| Earlier document excludes the answer and endpoint title has multiple words | 2,702 |
| Earlier document explicitly names the author endpoint | 1,231 |
| A native distractor without the answer is available | 1,227 |

The raw eligible rows are **65 linked and 1,162 unlinked**. The old greedy filter, capped at 96 per stratum, keeps **65 and 96** under exact title and question comparisons. The 65 linked rows are an upper bound before article-family qualification, rendering and actual training exposure checks. No prompt, sample record, score or held source roster was exported. The native score parity check uses separately archived development inputs.

The separately registered displayed-document scope admits 87 linked rows and also misses the target of 96. [Displayed-document source result](DISPLAYED_SOURCE_RESULT.md)

An owner-local first pass reproduced the 90,447-row title census. The second pass materialized only the metadata-admitted cases in memory. An initial job `54115107` stopped before opening source cases because an older PyArrow build shadowed the pinned build. Job `54115451` used the original PyArrow 25.0.0 environment and completed in 20 seconds. The aggregate SHA-256 is `2d6db973d7f9684e737fe40f982d2c1ef7907f4b7161c38d68b99e99ace77a21`. [Aggregate receipt](native-source-capacity.safe.json)
