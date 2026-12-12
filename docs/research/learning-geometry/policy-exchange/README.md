# How easy is a signal to read, and how much does the model use it?

The dot model made the encoding easier for our probe to identify. The radial model relied more consistently on the measured direction in its second-block query. This contrast held on selected positions with the same target token. It concerns the measured direction and these trained models. It does not establish a general advantage for radial attention.

![Decoding and intervention](../../../demo/policy.png)

## Set up a fair input comparison

Start with the [equal-length encodings](../space-attachment/README.md). In one encoding a space stands alone. In the other, selected spaces attach to preceding letters. A direct swap between separately trained models had a problem. Roughly one in six reattached targets used IDs unseen in training on separate spaces. We therefore trained every model with half of its windows in each format. Each window appeared once. Unseen target IDs fell below 0.1% per evaluation panel. Frequency and context still differ.

Use three training seeds crossed with three assignments of 16,384 windows. Compare dot attention to the parameter-matched radial ablation. We fitted a separate probe per model on FineWeb-Edu, then scored C4, arXiv and PubMed. All three sources had been examined in earlier studies. Each has 768 groups of four windows. We use 12,000 paired group bootstrap draws per source conditional on the nine fits. Model seeds are shared across assignments. Replicate counts do not represent independent corpora.

## The intervention

Select paired positions with a previous encoding change, the same last four input tokens, the same target and the same position. At these positions even the current token embedding and positional embedding agree. The first block can still carry information from further back.

Let x and y be the two first-block outputs at a position. Let u be the unit direction from one encoding's training-panel centroid to the other's. Classify a single input by which side of the midpoint it lies on. For a paired intervention compute

    d = ⟨y,u⟩ − ⟨x,u⟩
    patched x = x + d u

For example, take u = (1,0), x = (2,3) and y = (5,7). The patch produces (5,3). It copies the first coordinate and leaves the second alone. Adding (0,3) instead moves x by the same distance in an orthogonal direction. The [Lean proof](Exchange.lean) verifies projection, exchange, orthogonal preservation, restoration and matched displacement in finite-dimensional Euclidean space. The [axiom check](Exchange.audit) covers six statements.

Apply the patch only to the input to query normalization in block two. The keys, values and residual stream stay unmodified, including at earlier positions. Compare against four fixed orthogonal directions with the same signed displacement. This matches distance before normalization. It does not match the resulting distribution change. A separate intervention changes the residual stream alone. Adding back the removed component brought mean losses within 0.00001 millinats per token of the native path.

## The matched-target test

Positive numbers in the last four columns mean the exchange made prediction worse. Units are millinats per eligible next token, averaging both views. Control is the mean random-direction loss. Accuracy is the balanced accuracy of one linear probe.

| Source | Pairs | Dot accuracy | Radial accuracy | Dot vs native | Radial vs native | Dot vs control | Radial vs control |
|---|---:|---:|---:|---:|---:|---:|---:|
| C4 | 68,426 | 69.61% | 60.26% | −0.47 | +4.55 | +0.16 | +5.83 |
| arXiv | 65,196 | 71.03% | 61.22% | −1.36 | +4.25 | +0.29 | +5.89 |
| PubMed | 57,455 | 71.32% | 60.64% | −1.33 | +4.83 | +0.42 | +6.40 |

The planned test required mean accuracy over 60% on each source, positive lower 95% bounds against native and control, and positive excess over control for each assignment average. Radial passed and dot failed. Radial's excess over control was positive in all 27 fit-by-source cells. Its intervals were [5.68,5.99], [5.75,6.02], [6.24,6.55]. Individual radial probe fits sometimes scored below 60%. The dot effects varied sharply by seed. The evidence cannot rule out other useful directions in dot models.

## Relax the next-token selection

Choosing positions where the target agrees can distort a loss comparison. We therefore repeated the intervention on 235,692 positions, including 44,615 differing targets. **Correction.** The original history check counted the target itself. An [index audit](../matched-distance/STARTS.md) found 16 positions with no earlier difference. The following broader-set numbers retain the original denominators. The matched-target test above excludes those cases. The direction and all weights stayed fixed. Radial query exchange still raised mean loss by 3.17, 3.16 and 3.37 millinats on C4, arXiv and PubMed. The opposite displacement lowered it by 3.25, 3.83 and 3.85. Both exchanges require the paired representation.

The residual result changed the interpretation. On identical targets, residual exchange appeared to help both models. On the broader set it **hurt dot** by 14.07–23.75 millinats and **helped radial** by 15.58–17.22. A model can respond differently to the same geometric direction depending on the path it enters. These interventions are diagnostic and do not by themselves give a single-input correction.

## Can the model use the result without a second input?

We froze a correction requiring only the encoding label. In block two, move each query input away from the other encoding by the difference between the FineWeb-Edu centroids. Score **every** suffix target. The table now reports **savings in millibits per target byte**. Positive values favor the correction in the first two score columns. The last compares the two corrected models. These are losses of the specified token sequences. Brackets are nominal 95% paired group intervals.

| Source | Encoding | Dot vs native | Radial vs native | Corrected radial vs corrected dot |
|---|---|---:|---:|---:|
| C4 | Separate | -1.13 [-1.27, -0.99] | -0.60 [-0.67, -0.54] | +5.39 [+4.94, +5.84] |
| C4 | Reattached | -1.10 [-1.22, -0.99] | -0.22 [-0.29, -0.14] | +5.97 [+5.56, +6.36] |
| arXiv | Separate | +0.20 [+0.06, +0.34] | -2.45 [-2.52, -2.38] | -1.11 [-1.57, -0.65] |
| arXiv | Reattached | -2.46 [-2.58, -2.33] | +0.89 [+0.80, +0.97] | +10.82 [+10.33, +11.32] |
| PubMed | Separate | -0.96 [-1.07, -0.84] | -1.67 [-1.73, -1.61] | -1.07 [-1.51, -0.63] |
| PubMed | Reattached | -2.63 [-2.76, -2.50] | +0.11 [+0.03, +0.18] | +12.14 [+11.65, +12.65] |

The fixed correction failed. It needed positive lower limits against native and matched random offsets, and positive assignment averages, on every source in both encodings. Radial passed in two of six cells, dot in none. Corrected radial also lost to corrected dot on separate-space arXiv and PubMed. Retain the original models. Changing one component of a hidden state can reveal a dependence without supplying a useful update rule. A single projection can also encode other differences in the prefix. We do not claim a dedicated tokenization circuit or a general pretraining improvement.

[Methods](METHODS.md) · [Paired results](results.json) · [Prefix-only follow-up](broader.json) · [Full scores](offsets.json) · [Aggregate checks](check.py) · [Figure code](plot.py)
