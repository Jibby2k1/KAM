# Can causal centering recover the signal?

For both dot and radial decoders, subtracting the state readout’s running average improved next-token predictions over the odds-only baseline on six of nine previously examined sources. It hurt on Reuters and reviews. BillSum was inconclusive. On manuals, dot perplexity fell from 620.71 to 612.77. Applying the same correction one token late erased enough of its value that the on-time version won 16 of 18 comparisons. Neither decoder passed the full transfer rule.

![State corrections across nine sources, with paired uncertainty and the contribution of timing within documents](causal.png)

## What the decoder learned

On arXiv, the dot decoder’s hidden state carried two signals with opposite effects. Its average advice cost 15.196 bits per 1,000 bytes. Its fluctuations inside documents saved 3.201 bits even after charging them the full cost of changing probabilities. With the smaller between-document and between-block terms included, the raw readout cost 11.894 bits. Subtracting its running average turned that loss into a saving of 4.095 bits. This correction needs only a sum and a count.

On manuals, the corrected dot model saved 8.392 bits per 1,000 bytes over the odds baseline across nine starts (adjusted interval 4.498 to 12.263). Within each document, alignment with prediction errors contributed 8.457 bits. Changing the probabilities cost 3.327 bits, leaving about 5.13 bits from timing alone under this accounting.

Reuters illustrates the limit. An on-time correction beat a late one, but both lost to leaving the odds alone. For dot, within-document alignment contributed only 0.292 bits against a cost of 1.993 bits. The late control also drops the last correction, so it cannot isolate timing perfectly.

Both architectures passed 12 of the 16 required comparisons on books, manuals, reports and BillSum. On books the advantage over the raw readout was uncertain. On BillSum only the comparison with the raw readout passed. The evidence supports a shared property of these trained decoders. It leaves a radial advantage and generalization to unseen sources open.

## Matched loss and perplexity

Bits per scored byte. Lower is better. A adjusts the original odds. H uses the raw state readout. C subtracts the previous running average. L applies the correction one token late. O sees the full excerpt and is for diagnosis only.

| Source | Model | A | H | C | L | O | A PPL | C PPL |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Reuters | dot | 3.21666 | 3.21757 | 3.21834 | 3.21903 | 3.21827 | 120.25 | 120.55 |
| Reuters | radial | 3.20614 | 3.20713 | 3.20761 | 3.20830 | 3.20768 | 118.38 | 118.64 |
| Reviews | dot | 2.57507 | 2.57435 | 2.57596 | 2.57640 | 2.57578 | 193.59 | 193.94 |
| Reviews | radial | 2.56091 | 2.56024 | 2.56201 | 2.56244 | 2.56174 | 188.06 | 188.48 |
| XSum | dot | 2.46777 | 2.45791 | 2.45434 | 2.47160 | 2.45509 | 131.32 | 127.88 |
| XSum | radial | 2.45717 | 2.44710 | 2.44375 | 2.46116 | 2.44441 | 128.60 | 125.23 |
| arXiv | dot | 2.28965 | 2.30154 | 2.28555 | 2.28915 | 2.28575 | 126.61 | 125.52 |
| arXiv | radial | 2.29038 | 2.30221 | 2.28669 | 2.28981 | 2.28700 | 126.81 | 125.83 |
| C4 | dot | 2.60274 | 2.59900 | 2.59444 | 2.60456 | 2.59506 | 202.99 | 199.58 |
| C4 | radial | 2.59570 | 2.59194 | 2.58746 | 2.59752 | 2.58795 | 200.10 | 196.76 |
| Books | dot | 2.72536 | 2.72129 | 2.72056 | 2.72584 | 2.72086 | 212.03 | 210.04 |
| Books | radial | 2.71596 | 2.71168 | 2.71100 | 2.71615 | 2.71135 | 208.15 | 206.13 |
| Manuals | dot | 4.18989 | 4.19737 | 4.18149 | 4.19132 | 4.18398 | 620.71 | 612.77 |
| Manuals | radial | 4.20477 | 4.21448 | 4.19586 | 4.20562 | 4.19797 | 635.05 | 626.42 |
| Reports | dot | 2.14724 | 2.14630 | 2.14591 | 2.14935 | 2.14587 | 122.47 | 122.11 |
| Reports | radial | 2.13763 | 2.13664 | 2.13616 | 2.13957 | 2.13617 | 119.86 | 119.47 |
| BillSum | dot | 2.84996 | 2.85800 | 2.84854 | 2.85072 | 2.85035 | 81.55 | 81.37 |
| BillSum | radial | 2.88257 | 2.89051 | 2.88067 | 2.88353 | 2.88221 | 85.76 | 85.51 |

## Adjusted comparisons

Counts across nine sources and two geometries. For the final two rows a positive result means within-document alignment exceeded the full divergence cost.

| Comparison | Positive | Unresolved | Negative |
|---|---:|---:|---:|
| Running vs odds | 12 | 2 | 4 |
| Running vs raw state | 12 | 3 | 3 |
| Running vs delayed | 16 | 2 | 0 |
| Running within document | 12 | 2 | 4 |
| Raw state within document | 12 | 2 | 4 |

## What recurs?

We froze two [previously fitted predictors](../context-readout/README.md). A adjusts the decoder's own log odds of a rare token. H can also read its final hidden state. At each position both predictors assign probability to the same rare group of 208 vocabulary entries, each seen fewer than ten times as a training target. They leave conditional token probabilities within each group unchanged. Changing the rare odds therefore changes next-token loss by exactly the change in binary event loss.

Imagine that H adds 3, 5 and 4 to A's log odds. The offline mean is 4, so its three deviations are −1, 1 and 0. In a live prediction we have no earlier observations at the first position. At the second position we subtract 3. At the third we subtract the average of 3 and 5.

| Code | What we add to A | Three example shifts |
|---|---|---|
| A | Nothing | 0, 0, 0 |
| H | The state readout's raw difference from A | 3, 5, 4 |
| C | The current difference minus the mean of the earlier differences | 0, 2, 0 |
| L | The previous position's C correction | 0, 0, 2 |
| O | The current difference minus the whole document's mean | −1, 1, 0 |

Only O sees future context. It is an offline diagnostic. C requires one running sum and a count. The decoder still uses at most 150 previous tokens. The sum carries earlier advice across the entire excerpt and resets at each new document. We compute it from prefix sums, without feeding any recorded outcomes into the correction. The delayed control uses the same sequence of corrections one step late with the last correction omitted.

[The running-mean proof](prefix.md) shows why removing an arbitrary constant shift can still leave a nonzero average correction. It also proves that the sum of squared shifts can reach twice that of the offline calculation.

## How to distinguish timing from a change in the average

Let p be the probability assigned by A to the rare group, y the indicator of a rare answer, q the probability after adding shift v to A's log odds. At each position, the saving in nats is

$$
(y-p)v-D_{\mathrm{KL}}(\mathrm{Bern}(p)\Vert\mathrm{Bern}(q)).
$$

The first term rewards alignment with A's remaining errors. The divergence charges for moving probabilities. To see where the alignment comes from, split v into the source mean, the block mean minus the source mean, the document mean minus the block mean, and the deviation from the document mean. Multiply each by the residual y − p and sum. The resulting terms add exactly to total alignment. The [decomposition](parts.csv) converts these sums to bits per scored byte before averaging paired fits.

For the within-document test we subtract the entire divergence from the final term. A positive result means that the position-specific part of alignment alone outweighed that cost. A negative result could reflect poor alignment or large changes. This is an accounting identity. Actually subtracting a document mean changes the divergence too. The offline O comparison measures that different quantity.

## Scope and controls

The [prior study](../context-readout/README.md) describes the training, validation imbalance, calibration and screening. We used its nine paired starts for dot and radial decoders and loaded its selected readout weights. The five earlier panels and the 512 BillSum families each use 150 targets per window. Books, manuals and reports use 1,024 full native excerpts each. All nine sources were already scored. No weights were selected in this experiment.

We used 180,000 paired bootstrap draws over starts and blocks of 32 documents. Each resample uses the sum of loss differences divided by the sum of scored bytes and by log 2. Two-sided percentile bounds adjust for 90 comparisons by Bonferroni. A win needs a positive lower bound and at least eight favorable starts. The reverse rule gives a loss. For a geometry to advance, C must beat A, H and L and pass the within-document test on each of books, manuals, reports and BillSum. It must also avoid adjusted harm versus A on Reuters and reviews. These tests do not compare architectures directly.

[Design](PLAN.md) · [Scores and squared shifts](scores.csv) · [Paired intervals](tests.csv) · [Independent verification](independent.log). Replay requires private inputs and prior receipts.
