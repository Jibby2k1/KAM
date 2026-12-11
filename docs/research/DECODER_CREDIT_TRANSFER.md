# Decoder credit transfers to held court opinions

Giving the decoder more credit on the examples where memory already predicts the answer improves ordinary next-token prediction on previously unopened Supreme Court opinions. It also improves the same decoder when memory is disabled. The model architecture, memory reader and the AdamW update rule are identical across the four credit policies. [Training design and Lean checks](DECODER_CREDIT_TRAINING.md)

![Targeted decoder credit lowers held perplexity more than uniform and reversed credit, both with and without memory at evaluation](../demo/decoder-credit-transfer.png)

| Training policy | Active perplexity | Decoder-only perplexity |
|---|---:|---:|
| Ordinary memory likelihood | 33.8254 | 57.8140 |
| Targeted floor | **31.6713** | **52.0785** |
| Uniform extra credit | 32.7314 | 55.1155 |
| Reversed extra credit | 32.7676 | 55.0906 |
| Local-only training | 50.7220 | 50.7220 |
| Longer counts | 33.8196 | 57.7670 |

The selected floor lowers log loss relative to ordinary training by **65.802 [62.524, 69.000]** millinats per target with memory on and **104.478 [100.390, 108.787]** with memory off. With memory on it also beats uniform credit by **32.926 [30.914, 35.004]** and reversed credit by **34.032 [32.047, 36.102]**. The corresponding decoder-only gains are **56.679 [54.248, 59.020]** and **56.227 [53.505, 59.148]**. The floor passes every prespecified comparison on the court panel and the gains are positive for all three paired seeds. The threshold on decoder-only gain is +10 millinats against ordinary and +1 against each credit control, with an interval above zero and positive gains in every seed. The active loss must remain within 1 millinat of each reference under the paired interval and in every seed. The separately trained no-memory model still has better decoder-only perplexity.

The test has 85,522 targets from 55 opinions grouped into 34 docket dates. Paired 95% intervals resample dates and treat the three training seeds as fixed. The repeated-author and product-family grouping joins the dates into only three connected groups, too few for the prespecified sensitivity interval. The date intervals describe this publisher and evaluation design. [Aggregate scores and intervals](DECODER_CREDIT_TRANSFER_RESULTS.json) · [Supreme Court source](https://www.supremecourt.gov/opinions/slipopinion/25)

## What qualified

The court panel was reserved before development scoring. The initial economic releases retained 13,224 targets after overlap removal, below the minimum of 20,000. A replacement economic journal panel retained 22,551 targets across 17 documents, below the minimum of 20 documents. The source gates stopped both joint scoring attempts before any model outputs were computed. The court-only scope was recorded before scoring and used the same frozen court tape, model hashes, and decision rules. All three court tasks completed in HPG job 55234239. The evidence establishes single-publisher transfer. The planned two-publisher test has no result. [Economic journal source](https://apps.bea.gov/scb/issues.htm)
