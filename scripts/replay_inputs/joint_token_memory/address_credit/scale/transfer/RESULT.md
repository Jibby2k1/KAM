# Address supervision transfers to two new report genres

We evaluated the [six fixed 8.39M-target checkpoints](../RESULT.md) on late-2026 publications from the US Government Accountability Office and the US Geological Survey. The evaluation includes eight GAO oversight reports and eight USGS investigations. Each genre supplies **24,576 next-token targets**, with equal exposure per document. The inputs, checkpoints, and decision rule were sealed before scoring.

| Model | GAO PPL | USGS PPL |
| --- | ---: | ---: |
| Correct address labels | **229.16** | **244.44** |
| Dot | 234.15 | 258.21 |
| Age-shifted labels | 240.26 | 263.45 |
| Wider lexical | 242.78 | 263.37 |
| Dense, 256 positions | 861.60 | 1,188.76 |
| Dense, 1,023 positions | 915.68 | 1,224.90 |

| Genre | Control | NLL reduction, nats/token | Document interval | Document-and-seed interval | Extra eligible recovery |
| --- | --- | ---: | ---: | ---: | ---: |
| GAO | Dot | 0.02156 | [0.00874, 0.03383] | [−0.00326, 0.04915] | 7.50 pp |
| GAO | Age-shifted labels | 0.04731 | [0.03694, 0.05671] | [0.01324, 0.08192] | 8.93 pp |
| USGS | Dot | 0.05479 | [0.04761, 0.06264] | [0.03063, 0.07692] | 6.95 pp |
| USGS | Age-shifted labels | 0.07489 | [0.06554, 0.08605] | [0.04993, 0.10352] | 8.12 pp |

Correct labels pass all four prespecified comparisons against dot and shifted labels. Each requires at least 0.002 nats/token of lower NLL, a 95% paired document interval above zero, two positive paired seeds, and two points of additional eligible recovery. The expanded GAO interval includes zero against dot when resampling both documents and seeds. The fixed-checkpoint comparison with wider lexical saves **0.05776 [0.03597, 0.07892]** nats/token on GAO and **0.07461 [0.05863, 0.08714]** on USGS, using document-and-seed intervals.

The [official-document roster](ROSTER.tsv) and [tape audit](TAPE_AUDIT.json) record the selected document URLs, HTML and extraction hashes, and accepted windows. The exact-overlap check scans **81,854,976** earlier input offsets using **183,994** candidate prefixes and finds zero matches. The two genres broaden the tested source shift. Uncertainty is measured across the sampled documents within each publisher, and the earlier data audit scopes independence to document and exact-prefix evidence.

The [locked procedure](PROTOCOL.md), [score seal](SEALED.json), and [document-level score receipts](receipts.tar.gz) cover HPG jobs 54416829, 54416961, and 54416962. Extract the score bundle, copy this folder's protocol and seal into the extraction directory, then run `PYTHONPATH=../.. python summarize.py <replay-directory> ../SEALED.json <output-summary>` from this folder. The [full summary](summary.json) reports paired retrieval and decoder/readout decompositions for every arm.
