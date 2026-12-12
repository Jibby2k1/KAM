# What changed in training?

Each of four random starts (7631 through 7634) trained four small causal decoders from scratch. All weights learned together from next-byte prediction. Every arm within a seed saw the same shuffled examples in the same order. The 256-way input table and independent output table, two width-32 blocks, four heads, 75-unit SwiGLU layers, sinusoidal positions and causal mask were shared design choices. AdamW used learning rate 0.001 and weight decay 0.01 throughout, in float32. Each update covered 32 windows of 128 targets. No checkpoint selection.

The query treatment applies SiLU to each projected query and restores its original Euclidean norm before scaled dot-product attention. Keys and values use the usual projections. This isolates the live KAM query component. Neither arm has a separate memory bank or a radial key penalty. A comparison between full systems would answer a different question.

## A change of coordinates

Let E be the initial input table. Weight its rows by the empirical input byte frequencies p from the first training batch. Set C = Eᵀ diag(p) E. The fixed symmetric positive square root M of 0.95 C / mean(diag(C)) + 0.05 I performs the compensation. Ordinary coordinates take M = I. Initialize the free table at Z₀ = E M⁻¹ and supply E + (Z − Z₀) M to the decoder. This whitens a regularized uncentered moment in parameter space. Centering the computation on Z₀ eliminates initial roundoff differences. Every effective table T is reachable at Z = Z₀ + (T − E) M⁻¹. The output table is independent. There are no extra learned parameters.

AdamW updates Z, so the intervention can change effective step size and direction. The figure measures the participation ratio tr(C)² / tr(C²) on the effective input table through training, always using the original p. Equal eigenvalues over k active axes give a value of k. The diagnostic describes the input table and cannot establish that attention used a particular direction.

## Evidence and scope

The training reservoir is the previously used WikiText-103 raw byte tape (Salesforce, CC BY-SA 3.0, sourced from Wikipedia). Score all 9,941 test windows grouped by 61 articles. For transfer, score the last 128 target bytes in each of 9,273 previously evaluated Congressional Research Service windows, grouped by 128 reports via EveryCRSReport. Each window starts with one conditioning byte. One token equals one byte, so perplexity is two raised to bits per byte. Aggregate perplexity uses mean log loss over seeds. These are opened diagnostics.

Resample four seeds and the original number of document groups independently with replacement, keeping all paired cells together. Recompute bits divided by sampled bytes for each of 20,000 draws. Intervals are pointwise 2.5th to 97.5th percentiles. The scores also give paired t intervals across four seed means. Few seeds limit inference about new fits. No inference to a population of publishers.

For each panel, require both the whitened query gain and the increase over ordinary query gain to clear 0.005 bits per byte at the lower confidence bound with positive signs in every seed at both 2,048 and 4,096 updates. Upper interaction bounds below 0.005 at both endpoints reject a useful interaction under this rule. Other outcomes are inconclusive.
