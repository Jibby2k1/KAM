# Fixed local context control for the opened joint diagnostic

## Question and status

Can an ordinary interpolated count model trained on the same text explain the difficulty of these short-context likelihood panels? The panels already informed earlier research. This comparison is diagnostic. It tests neither new-source confirmation nor the causal use of older memory. No evaluation outcome will select any order, smoothing parameter, vocabulary, interpolation weight or prefix length.

## Frozen estimator

Use a vocabulary of 2,046 zero-based tokens. Set the unconditional probability of token y to

    p0(y) = [c(y) + 1/2] / [N + 2046/2].

For each context length k from one to five, let h be the last k observed tokens in the current row. Count n(h) occurrences with an observed following label in the fitting data and T(h) different following labels. Let c(h,y) count the label y after h. Apply interpolated Witten–Bell weights

    pk(y | h) = [c(h,y) + T(h) p(k−1)(y | suffix(h))] / [n(h) + T(h)].

An unseen context backs off to the suffix without a penalty. Only contexts wholly present in their own row contribute counts. Each transition contributes once to the unconditional count and once to each available conditional table. Sum over labels to obtain [n(h)+T(h)] / [n(h)+T(h)] = 1 for observed contexts. The strictly positive unigram makes every recursively interpolated probability positive. Interpolation also assigns lower-order weight to already observed continuations.

**Primary model** uses up to five preceding tokens, equivalent to a six-gram maximum order. Also report all smaller depths zero through four to expose the conventional one- through five-gram series. All depths are fixed beforehand. Report all results, with no best-depth choice or model selection. No count updates on evaluation text.

## Fixed inputs and accounting

Read only the four sibling integer arrays plus their local input receipts. Verify shapes, dtype, token bounds and recorded hashes. Fit on all 16,384 rows of 129 tokens in fit.npy, covering positions t = 0 through 127 with next token row[t+1]. There are exactly 2,097,152 training transitions. Reset at each row. A context of k tokens can first be counted at t = k−1. No padding, artificial boundary transitions or extra corpora.

Evaluate only t = 64 through 127 of each held row and each JOSS row. Each method scores 64 next-token labels per row. The first scored label is row[65], and the last is row[128]. The held array has 1,536 rows grouped as 384 consecutive blocks of four hosts' windows, each block belonging to one host. The JOSS array uses 2,567 rows and integer day groups from groups.npy. These are the rightmost 129 tokens of previously selected windows. Expected denominators are 98,304 held targets and 164,288 JOSS targets. Keep host and publication-day groups intact and available for paired reductions. This JOSS endpoint differs from the full-length earlier evaluation.

Report total negative natural log probability divided by total target count and its exponential as perplexity. Keep group-level loss sums, counts, cumulative sums by target position, and row sums at every depth. This estimator is deterministic and has no seed uncertainty. It uses the same label exposure with different storage and work from a neural decoder. No compute or parameter match and no causal retrieval inference are implied.

## Validation gates

Before reading any real evaluation data, check the sparse implementation against an independent dictionary recursion on a small generated corpus. Enumerate all outcomes to check strict positivity and normalization across seen, unseen and duplicate contexts. Test boundary resets, exposure counts per depth, future-token replacement, last-64 alignment and exact cumulative accounting. Verify fit and evaluation arrays remain unchanged. Compare grouped and pooled sums in float64 and report distinct context and continuation counts. No GPU, remote access, tuning, task submission or publication.
