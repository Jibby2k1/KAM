# What jointly trained token memory learns on previously scored text

In a four-arm model trained from initialization, wider lexical retrieval had the lowest mean next-token loss on all three previously scored text panels. Dot retrieval recovered some correct continuation tokens that the original lexical bank missed, yet it assigned worse probabilities overall. These diagnostics help explain why the earlier result with a frozen language model cannot establish that the same geometric address rule improves joint pretraining.

| Previously scored panel | Targets | Source groups | Wider lexical PPL | Dot PPL | SiLU PPL | Product PPL | Dot loss reduction versus wider lexical, nats/token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FineWeb-Edu | 131,072 | 795 | 642.79 | 652.16 | 651.09 | 650.35 | −0.01448 [−0.02496, −0.00422] |
| Books | 98,304 | 8 | 868.82 | 874.06 | 872.26 | 870.44 | −0.00601 [−0.01355, +0.00356] |
| Federal Register | 98,304 | 8 | 309.64 | 320.74 | 321.34 | 320.12 | −0.03522 [−0.04382, −0.02652] |

Perplexity is the exponential of pooled token NLL. Intervals resample source groups and the three paired training seeds. The estimates refer to GPT-2 tokenization, the small model, and 1,048,576 supervised targets per arm and seed. The four arms share 11,444,570 parameters, seed-specific initial decoder weights, and the exact exposure schedule. All 12 fits and opened score jobs finished using RTX PRO 6000 Blackwell GPUs outside Bala. Each inference query reads 16 recent and eight older positions from a causal memory of at most 1,024 tokens.

## More novel hits can coexist with higher loss

The dot shortlist contained at least one correct value at 20.39% of FineWeb-Edu targets and the widened shortlist at 33.91%. Among all targets, dot supplied a correct value missing from its lexical bank on 12.58%, compared with 11.59% under wider lexical. The same qualitative pattern holds on the other panels. Comparing the two arms therefore requires both total and novel coverage. A model can gain unique hits and simultaneously give up a larger number of hits elsewhere.

The trained decoder and live memory can each change token loss. Let C be cropped decoder NLL and F be final NLL. The difference between wider lexical and dot is

    F_wide − F_dot = (C_wide − C_dot) + ((C_dot − F_dot) − (C_wide − F_wide)).

On FineWeb-Edu the mean contributions are −0.00455 nats/token for the decoder term and −0.00993 for the live read. On regulatory text they are −0.02933 and −0.00589. These are an arithmetic decomposition of the trained systems. The paired source-and-seed intervals for the individual live-read differences cross zero on each panel. The intervention that moves equal vote mass from a correct candidate versus from a wrong candidate changes dot loss when the edit is possible, with mean penalties of 0.2511, 0.1821 and 0.2114 nats on edited FineWeb-Edu, book and regulatory positions. It holds gates, candidate positions and the fitted decoder fixed.

## What the direct address objective must show

A correct token outside the hard shortlist can receive a direct signal from a full-pool correct-mass objective. Whether that signal improves rank is a separate mathematical question. With four equal wrong candidates of weight one, two correct weights of 1.10 and 0.01 give 21.7% correct mass and one top-four hit. Moving those weights to 0.99 and 0.98 raises the correct share to 33.0% and leaves all four wrong candidates ahead. Lean checks this example for every positive shortlist size, as well as the fact that the largest correct score determines whether enough wrong scores outrank it. Ties need a specified boundary rule.


[Aggregation replay and proof checks](REPLAY.md) · [Scorecard](../../../docs/research/BENCHMARKS.md) · [Worked plots and explanation](https://www.raulv.dev/KAM/research-archive.html#joint-token-memory)
