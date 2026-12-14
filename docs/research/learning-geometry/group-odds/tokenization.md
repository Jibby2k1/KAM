# How segmentation changes the novelty label

On 256 previously opened development windows, the same text produced radically different fractions of new targets. The definition is simple. A target is **new** if its ID never appeared earlier in this window. Only prior IDs enter that check. The label uses the observed next ID, so a predictor cannot use this label as an input.

![New target rates and entropy by prefix length](novelty.png)

| Representation | New / total in identical spans | New | Bits per label | New at shared starts | Pooled → prefix-binned label bits per byte |
|---|---:|---:|---:|---:|---:|
| Original BPE | 28,382 / 38,327 | 74.05% | 0.826 | 73.20% | 0.2754 → 0.2570 |
| Alternate BPE | 25,407 / 52,595 | 48.31% | 0.999 | 67.53% | 0.4571 → 0.4425 |
| Bytes | 8,794 / 114,956 | 7.65% | 0.390 | 14.34% | 0.3897 → 0.3220 |

**Prefix length changes the interpretation.** For original BPE, novelty fell from 93.61% in the first bin to 59.83% in the last. As the two labels became more balanced, their entropy rose from 0.343 to 0.972 bits. For bytes, novelty fell from 30.85% to 1.61% and entropy fell with it. Longer windows contribute more observations at the right edge. These comparisons mix position and window composition.

**Whitespace accounts for much of the difference in target counts.** Alternate BPE produced 15,981 whitespace-only targets with 151 new. Original BPE produced 233 with 119 new. Omitting whitespace-only targets while retaining all history narrowed the original–alternate rate gap from 25.75 to 5.21 percentage points. Omitting punctuation-only targets instead gave 74.91% and 48.39%. Restricting to targets containing neither whitespace nor punctuation gave 72.35% and 70.03%. These subsets differ across segmentations.

**Formatting also changes identity.** Delete ASCII whitespace inside each token and compare on the same surviving targets after dropping empty identities. Original BPE novelty fell 74.19% → 70.05%. Deleting punctuation alone gave 74.91% → 73.11%. Deleting both gave 75.26% → 69.29% for original BPE and 70.48% → 68.97% for alternate BPE. This sensitivity merges identities in the history as well as the target, with token boundaries frozen.

### Scope and audit

All 151 original IDs per window round-tripped exactly. In the native view, excluding each initial ID reproduced 28,455 new among 38,400 original targets. The alternate uses an archived 2,046-piece word merge table directly on bytes, without external word splitting. Both BPE representations had the same vocabulary size. The shared span begins at the first common positive token boundary, retaining the preceding history. Of 115,968 bytes, 1,012 served only as initial history. The shared-start view uses 30,238 positions with identical byte prefixes. Token extents can differ and future bytes can affect which starts qualify.

Binary entropy is h(p) = −p log₂ p − (1−p) log₂(1−p). Multiplying by target count and dividing by span bytes yields the in-sample cost of encoding only these labels at their observed frequency. The binned version sums costs separately by prefix bin. Neither includes token identity costs or estimating the rates on new data. These statistics establish no predictive advantage, calibration gain or language-model loss improvement.

[Rates](rates.csv) include pooled and equal-window means. Index bins 0–4 denote 1–32, 33–64, 65–96, 97–150 and 151+ preceding IDs. Byte bins 0–6 follow the figure. The incidence key “both-present” denotes at least one character in the union of the two ASCII sets. [Identity sensitivity](collapse.csv) and [coding references](reference.csv) use shared spans.
