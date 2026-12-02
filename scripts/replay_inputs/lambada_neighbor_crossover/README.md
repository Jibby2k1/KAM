# E190 · Separate the neighboring tokens from their positions

This exploratory crossover reuses the 256 E180 passage components. The untouched, three KAM and three dot readers use their original loaded checkpoints. Each restricted view shows the same local 32 and the same distant center. Six independently chosen donor tokens are placed in either the real or sham slots, yielding the following untouched final-word results with the actual center.

| Six donor tokens | Slots | Greedy accuracy | Word NLL |
| --- | --- | ---: | ---: |
| Sham | Sham | 16.41% | 5.58315 |
| Real | Sham | 23.05% | 5.35024 |
| Sham | Real | 38.67% | 3.25644 |
| Real | Real | 65.63% | 1.63346 |
| Full passage | All | 75.39% | 1.00034 |

Averaging over the two positions, real content improves word loss by **0.92795 [0.74955, 1.10114]** nats. Averaging over the two payloads, real slots improve loss by **3.02174 [2.67664, 3.37840]** nats. The real-content effect is **1.62298 [1.35396, 1.89675]** at native locations and **0.23291 [0.05123, 0.41272]** at sham locations. The paired interaction is **1.39007 [1.09272, 1.69970]**. At the sham center the average real-content effect is **−0.13367 [−0.30682, +0.03578]**. Intervals resample source groups and, for adapter contrasts, the matched three seeds. The aggregate includes both centers, both conditional effects per factor and all seven checkpoint contributions. [Full aggregate](receipts/aggregate.json)

The position intervention changes the relative geometry of the six keys and can affect which earlier states mix during the forward pass. Some crossed combinations are unnatural. This makes their scores useful for mechanism discovery within this reused cohort. The exact source census found only 17 qualifying untouched components under the original distance bin and 70 under the nested wider bin, short of 192. Passage components were established using normalized passages, and book identity was unavailable. [Source census and stop](source-census/source-census.json) · [Frozen crossover](gpu/CROSSOVER_PROTOCOL.md)

All 10,752 original full, local and four diagonal scoring rows agree exactly against E180, before opening E180's scorer roles. The GPU scored the blind ten-view inputs and CPU separately joined scores with roles after seal. Jobs **53742589** and **53743363** completed in **4:10** and **0:05**. [Scheduler receipts](receipts/slurm-accounting.txt) · [Locked source and replay](gpu/CROSSOVER_REPLAY.md)

Run `python3 -B verify_public.py` to check aggregate identities, scope flags and public receipts. The model replay requires the separately protected E180 wire, scorer roles, original scores and registered checkpoints. This package includes count-only receipts and source code.
