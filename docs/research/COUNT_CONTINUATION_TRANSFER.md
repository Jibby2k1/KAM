# Count continuation on two independent sources

In the archive, a count-based memory helped predict what follows an observed token. We tested the same fixed read on 25 Bank for International Settlements speeches and 32 Project Gutenberg essay volumes from authors excluded from three prior book inventories. We selected both roles from publisher metadata and removed matching archived spans before model inference. The overlap screen covers 11 registered fit, development, and previously opened tape roles. Gutenberg catalog release dates refer to the digitization. BIS dates refer to publisher posting. [BIS index](https://www.bis.org/speeches/central-bank) · [Gutenberg catalog](https://www.gutenberg.org/ebooks/offline_catalogs.html)

Each comparison uses the same frozen decoder, tokenizer, historical accesses, and scored targets. The ordinary baseline counts successors at the longest matching suffix up to four tokens. The stronger baseline backs off across suffix lengths. The tested read retains the original count predictor and adds a one-eighth contribution from historically visible continuations of the observed first token. The remap preserves the set of available continuations and reverses their assigned probabilities within each query. It leaves the first-token prediction unchanged.

![Longer prefixes more than double eligible queries on each source. The prediction benefit over backoff is clear on BIS speeches and unresolved on the essays. Neither beats the remap.](../demo/count-continuation-transfer.png)

## The benefit travels to speeches, with no resolved gain over the remap

Improvements are in **millinats per target**, with paired 95% intervals. The groups are 15 publisher country categories for speeches and 32 authors for essays. The analysis pairs the three frozen seeds within each group.

| Source | Targets | Over longest-suffix count | Over stronger backoff | Over remapped backoff |
| --- | ---: | ---: | ---: | ---: |
| BIS speeches | 28,274 | +0.361 [0.104, 0.556] | +1.117 [0.627, 1.486] | −0.021 [−0.123, 0.081] |
| Gutenberg essays | 46,043 | −0.203 [−0.315, −0.085] | +0.115 [−0.071, 0.313] | +0.036 [−0.048, 0.109] |

The suffix contrast uses the suffix-based predictor and its own continuation version. The backoff and remap contrasts share the stronger predictor. Backoff perplexity moves from **25.9958 to 25.9667** on speeches and from **26.2095 to 26.2065** on essays. The registered requirement was at least +0.3 millinats per target with a positive interval over the stronger baseline and the same-support remap in each role. It did not pass. The speech result supports adding this candidate distribution on that source, while the probability assignment within that support remains unvalidated.

## Why coverage changes the result

Using 512 prefix bytes, there are 249 eligible speech targets, with the actual continuation present in 152. The essays give 381 eligible targets, with the actual continuation present in 235. Both sources include many predictions the read cannot change, and both have almost the same supported fraction among eligible cases. The size of the gain where the candidate is present differs much more. It averages **0.293 nats** for speeches and **0.106 nats** for essays against backoff. The loss when support is missing is exactly (log(8/7)), about **0.134 nats**, because the mixture retains seven eighths of the original probability. [Checked Lean proof](ContinuationDose.lean)

On exactly the same targets, about 1,024 prefix bytes raise the eligible counts to **550** and **870**. This is a model-blind coverage result. The decoder's trained position table limits the prediction comparison to the 512-byte condition.

The CPU source seal (HPG 55225386) and all three GPU scoring cells (55225437) completed. The initial suffix control re-expressed the stronger recursion in occurrence weights. A distinct longest-suffix replay (55225675) repaired that comparison and reproduced every grouped backoff and remap score exactly. All GPU jobs used RTX resources outside Bala. Neither previously sealed Federal nor encyclopedia role entered this comparison. The intervention tests counts and frozen predictions, with no claim about learned routing or pretraining improvement. [Aggregate scores and archive audit](COUNT_CONTINUATION_TRANSFER_RESULTS.json)

## Which targets enter and leave when history grows?

A paired CPU replay tracks candidate support at both prefix lengths on each fixed target. The longer history opens new opportunities while also changing which count ties admit a query.

| Source | Eligible at both lengths | Eligible only at 512 bytes | Eligible only at about 1,024 bytes |
| --- | ---: | ---: | ---: |
| BIS speeches | 189 | 60 | 361 |
| Gutenberg essays | 320 | 61 | 550 |

Among queries eligible at both lengths, the longer history adds candidates in 42 speech and 82 essay cases, and never removes a supported candidate in this replay. Eligibility itself is not nested because the lexical count ties can change. The observed target is supported only under the short history for 44 speech and 41 essay cases, and only under the longer history for 223 and 336. This measures support and access, with no new decoder predictions. The paired CPU replay completed in HPG job 55226670 using the original source seal. [Updated aggregate](COUNT_CONTINUATION_TRANSFER_RESULTS.json)
