# The frozen NOAA reader failed the initial competence gate

Untouched Llama 3 8B Instruct preferred **A in all 448 presentations**, including every reversal of the two answer choices. Strict accuracy was **0/14 diagnostic contexts** with full evidence and **0/14** when the reader saw the exact target observation alone. Both controls gave **56/112** correct diagnostic presentations when each answer order was scored separately and pooled. All three registered criteria missed. The typed evaluator verified the correct endpoint and matching evidence scope for all **112** source queries. [Frozen protocol](READER_DEVELOPMENT.md) · [Graded aggregate](noaa-reader-development.safe.json) · [Answer-key-independent letter audit](noaa-format-order.safe.json)

| Cohort and control | Correct presentations | Correct in both orders | Every view correct in the context |
| --- | ---: | ---: | ---: |
| Diagnostic, target observation only | 56/112 | 0/56 | 0/14 |
| Diagnostic, full evidence | 56/112 | 0/56 | 0/14 |
| Natural fillers, target observation only | 56/112 | 0/56 | 0/14 |
| Natural fillers, full evidence | 56/112 | 0/56 | 0/14 |

The two answer tokens were native IDs 32 and 33 after the exact shipped Llama chat template. Target-only inputs were all 87 tokens. Full inputs were all 152 tokens. Neither control produced a tie. Full-evidence diagnostic raw B-minus-A margins averaged **−13.254** in the first answer order and **−12.651** in the reversed order. Target-only raw margins averaged **−11.692** and **−10.369**. These values show a large common letter preference. Adding the other scopes lowers the mean gold-oriented diagnostic margin by **0.604 logits [0.551, 0.658]**, even though pooled accuracy is flat. The native result tests one carrier and forced choice readout. It gives a reason to check the rank signal across balanced option orders before attributing any failure to binding or model architecture. [Verified token render](reader_token_render.safe.json) · [Frozen format diagnostic](FORMAT_DIAGNOSTIC.md)

The baseline worker `54075933` ran on an authorized non-Bala NVIDIA L4. Owner CPU job `54076779` matched the complete blinded tape to the frozen orientation and released only aggregate scores. No independent NOAA role, four-world intervention or training fit was opened under this protocol. [Owner reduction and fixtures](READER_REDUCTION.md)

The subsequent option-order diagnostic recovers 42/56 target-only queries and 28/56 full-evidence queries using both margins. The independent role remains closed. [Format diagnostic results](FORMAT_RESULTS.md)
