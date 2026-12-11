# Frozen memory cues transfer to two independent sources

A six-coefficient reader trained on archived web text improves next-token predictions on fresh Python Enhancement Proposals and House of Commons debates. The decoder, count gate, memory candidates, fitted cue weights and evaluation criteria were frozen before either source was scored. The gains come from cases where count memory gives competing tokens tied support. [Archived cue study](CAUSAL_MEMORY_CUES.md)

![Source-wise paired gains versus counts, temperature and rotated cues, and separate contributions of tied and broader candidates](../demo/causal-cue-transfer.png)

## Matched outcomes

| Independent source | Documents | Prediction targets | Counts perplexity | Cues perplexity | Gain over counts | Gain over temperature | Gain over rotated cues |
|---|---:|---:|---:|---:|---:|---:|---:|
| Python Enhancement Proposals | 31 | 42,939 | 22.7719 | 22.5862 | +8.189 [7.318, 9.033] | +5.847 [5.286, 6.416] | +8.155 [7.378, 8.919] |
| House of Commons debates | 44 | 58,331 | 19.8539 | 19.7571 | +4.888 [4.443, 5.368] | +3.388 [3.056, 3.751] | +5.068 [4.636, 5.565] |

Gains use millinats per ordinary next-token target. The paired intervals resample 31 proposal documents and 28 Commons sitting-date or title-family components with the three trained readers held fixed. Both sources pass the minimum +1 gain, positive interval and three-seed direction requirements for all controls. Larger-cluster checks, based on 20 PEP author components and 11 Commons calendar-week components, preserve the sign of all intervals. [Aggregate source results](FRESH_CAUSAL_CUE_TRANSFER_RESULTS.json)

## What changed predictions

On Python proposals, ties contribute +8.334 millinats per all targets and the broader eligible cases contribute −0.145. On Commons debates, those contributions are +5.494 and −0.606. Reassigning cue scores among the same candidates removes the gain, and count-confidence adjustment alone recovers only part of it. The experiment establishes transfer for the visible evidence cues within this frozen next-token reader. Improvements from end-to-end pretraining remain open.

We used the official PEP metadata and the official UK Parliament archive. Python proposals were created in 2026 through December 10. Commons debates were selected by a fixed hash from the September 1 to December 10, 2026 inventory. Each retained window has an authentic contiguous older prefix and the same short decoder input for every arm. The overlap audit checked 17 earlier training, development and opened evaluation tapes with normalized byte spans and word shingles. The two existing reserved source panels stayed sealed. [Python PEP API](https://peps.python.org/api/) · [UK Parliament Hansard](https://hansard.parliament.uk/search/)

HiPerGator CPU job 55229910 sealed both panels, and all three RTX 6000 scoring tasks in array 55230059 completed successfully. Raw text and document-level receipts remain in the private research workspace.

A later causal replay finds that most of this gain comes from changing mass between evidence classes. Tied target membership identifies where improvement occurs in the source. [Allocation intervention](CUE_ALLOCATION_AND_CONTINUATION.md)
