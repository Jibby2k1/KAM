# Context readout development panels

The archive contains 20,480 historical held windows per source. Earlier continuation work used the first 16,384, so we screened only the last 4,096 from each source. The prior development set matched the first 512 eligible windows per source exactly. We excluded those before taking the first 2,048 qualifying rows for fitting and the next 1,024 for validation, independently per source. No filtering depended on rare-token presence. Each saved array stacks news then medical with equal document counts. Each row contains 151 token IDs giving 150 targets. The resulting slices in each source were [16896, 18944) and [18944, 19968), using zero-based indices. The final 512 per source remain outside these arrays.

Reference checks included 32,768 decoder training windows, 1,024 prior development windows, the five historical source panels and both full views of the three transfer panels. This gave 43,520 reference document digests and 5,920,065 distinct 32-token fingerprints. No document digests or contiguous 32-token sequences collided between any selected documents or with these references. The script checked the saved arrays against the original slices and repeated the sequence check with a second fingerprint. Different archives use their own conventions for full-document hashing, including whitespace normalization. These screens cannot exclude semantic near duplicates. Use the panels as historical development data.

| Panel | Source | Targets | Rare targets | Documents with rare targets |
|---|---|---:|---:|---:|
| Fit | News | 307,200 | 1,418 | 634 |
| Fit | Medical | 307,200 | 16 | 4 |
| Validation | News | 153,600 | 699 | 324 |
| Validation | Medical | 153,600 | 19 | 3 |

A rare target appeared fewer than ten times in the original decoder training labels. Almost all positives come from news. A predictor that identifies the source could improve pooled results without learning fine-grained context. Examine source-specific performance and treat the sparse medical estimates cautiously. The logged token counts were computed after selection.

[Builder and audit](split.py) · [Execution log and array hashes](split.log)
