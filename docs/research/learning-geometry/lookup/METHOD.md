# A controlled continuation lookup

Freeze the short decoder at step 8,832. The earlier bank holds 510–515 bytes before its ordinary prefix. At each prediction, take the last four visible short tokens and find the longest suffix that occurred immediately before any bank token. Average the continuations of all maximal matches. If nothing matches, use every bank token. At a bank boundary only complete suffixes qualify. The keys exclude their own continuation. This is a fixed rule. Only the mixture weights learn.

The positional dot control concatenates four one-hot vectors on each side and multiplies the dot product by log 4 before softmax. It rewards matches even across gaps. The one-token control uses all exact previous-token matches, defaulting to frequency. Frequency counts all slots. All methods see the aligned confidence bin, even frequency. Each separately fits four mixture weights on development hosts and calibrates one multiplier on different hosts. A second dot comparison reuses the aligned weights exactly. The zero-batch starting point sets every weight to 1/16 without calibration. The next points use 8, 32 and 115 batches, with three windows in the last batch. Only the final point decides.

## What the intervention preserves

Let p be the frozen decoder law, a the mixture weight, w the normalized slot weights and v the continuation tokens. For any permutation π let

    qπ(t) = Σᵢ wᵢ 1{vπ(i) = t}
    Pπ(t) = (1 − a)p(t) + a qπ(t).

Summing the indicators over the vocabulary gives one per slot. Thus each Pπ sums to one and the memory contribution sums to a. The decoder, slot scores, normalizers, match confidence, token counts and support of the raw bank are held fixed. The *weighted* support can change. For the original assignment I and observed token y,

    PⅠ(y) − Pπ(y) = a Σᵢ wᵢ [1{vᵢ = y} − 1{vπ(i) = y}]
    lossπ − lossⅠ = log(1 + a [qⅠ(y) − qπ(y)] / Pπ(y))
    TV(PⅠ,Pπ) = a TV(qⅠ,qπ).

The loss identity follows by dividing the probability difference by the positive sham probability, adding one and taking logs. TV follows by summing absolute differences and halving. If y never occurs in the bank, both assigned probabilities are (1 − a)p(y). Every exchange effect is zero there, and the loss penalty against no bank is exactly −log(1 − a). Uniform slot weights are invariant under either exchange. A two-token fair base with a deterministic correct lookup and swapped values has benefit log((1+a)/(1−a)) over the swap. With an independent fair target both assignments instead have the same expected loss.

One sham cycles slots within equal byte widths using a deterministic bank-only seed. The other rotates by half the slot count rounded down. Neither uses observed outcomes. Repeated values and unchanged slots remain. The exchange holds keys fixed even where a changed value would have appeared in a later key. This isolates the read operation and does not simulate a rewritten document. A benefit can come from literal repetition or formatting. It cannot identify a semantic mechanism or a change in the underlying data law.

## Reading the evidence

Use natural log loss per target. Gains are comparator loss minus aligned loss in thousandths of a nat. In scores.json, gain instead gives each named arm against no memory, contrast gives aligned against the named arm, and change gives full-law total variation and the fraction of observed probabilities changed (absolute log difference above 1e−12). Repeat means present anywhere in the extra bank, even if also present nearby. The three decoder seeds stay paired within each of 24,000 bootstrap draws over hosts or dates. Pool sampled target totals. Intervals condition on the fitted models, with no multiplicity correction. The decisive Web comparison requires positive gains for each seed and a positive lower 95% endpoint, plus positive mean gains on each publisher. Apply jointly to no memory and both shams for content, then separately to both dot controls, one-token copy and frequency for superiority.

These panels had already informed research. Exact short and long window hashes are disjoint across the anchor replay, fit, calibration and diagnostics. Web host partitions are disjoint for the new readout. This does not exclude near duplicates or training exposure. No new test data were opened.
