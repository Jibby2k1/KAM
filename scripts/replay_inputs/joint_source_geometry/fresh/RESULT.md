# The jointly trained source reader transfers to fresh text

The same frozen 1,024-step historical-context model improves next-byte likelihood over the equal-parameter query-context model on new book authors and later Federal Register issues. At the fixed training exposure of 1,048,576 WikiText byte targets, every paired seed has a positive effect on both independent cohorts. Both clear the registered 0.002-nat practical margin with a positive 95% document interval.

| Fresh cohort | Targets / documents | Short dot perplexity | Same-exposure count | Affine cache | Query-context cache | Source-context cache | Source NLL saved vs query |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eight books and essays | 32,768 / 8 | 16.29682 | 12.37514 | 11.02255 | 11.02982 | **10.96320** | +0.00606 [0.00537, 0.00666] |
| Later Federal Register | 32,768 / 8 | 17.20075 | 9.85655 | 6.29088 | 6.29846 | **6.26811** | +0.00483 [0.00414, 0.00553] |

Perplexity uses byte-level likelihood. The selected seven-byte count baseline still leads on the earlier WikiText publisher test. The held claim applies to the same small architecture and retrieval rule across new document IDs and authors or issue dates. The data add a nonfiction and temporal shift within the prior publisher families.

## Readout interventions

Moving the same weight away from correct distant values increases source-arm loss by 0.73379 nats per qualified byte on books and 0.53722 on Federal Register, on 20,963 and 21,315 matched targets respectively. Moving that weight only among wrong values gives an exact zero change in the raw probability of the true byte. Shuffling source-prefix assignments with trained weights fixed gives effects of +0.000034 [−0.000025, 0.000090] and +0.000050 [−0.000061, 0.000145] nats per byte. The inferred role of the historical prefix concerns how it changes training. The earlier separate decoder/head crossover locates the effect in the trained decoder and shared embeddings on opened corpora. [Opened crossover](../RESULT.md#crossing-trained-decoders-and-retrieval-heads)

## Frozen-source audit

The eight book identities and authors are locked by their public metadata. The Federal Register issues are dated from October 2025 through May 2026. The overlap audit compared 98,178 candidate target-aligned 128-byte prefixes against 118,838,097 offsets in earlier pinned tapes. It found and excluded windows containing 1,973 shared exact prefixes before held scoring. The two final roles contain eight groups apiece at equal target count. The 12 Turin L4 tasks and three CPU stages completed on HPG. The CPU aggregate reproduced byte for byte. [Registry](SOURCE_ROSTER.tsv) · [Tape receipt](tape/receipt.json) · [Pre-score seal](CONFIRM.json) · [Full grouped aggregates](result.json) · [Slurm receipts](hpg-receipts.txt)

The same locked training checkpoints, paired parameter counts and evaluation code are used throughout. The pre-score seal includes the exact already-selected count reference. The exposed data and parameters used in training are documented in the [parent comparison](../PROTOCOL.md). [Independent protocol](PROTOCOL.md) · [Replay digest](CPU-REPLAY.txt)
