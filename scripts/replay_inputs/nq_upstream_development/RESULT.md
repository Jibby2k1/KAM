# Natural Questions responds to witness removal, with few matched donor edits

Removing the annotated witness lowers the likelihood of the verified short answer on all 52 development articles relative to a same-article sham edit. This holds across the three fixed adapter fits and at both saved ages for linear and SiLU queries. The donor-edit phase stayed closed because only **11 of 52 articles** had matched edits at all 12 checkpoint states, below the required 24. [Registered protocol](PROTOCOL.md) · [Exact aggregate](stock-review.safe.json) · [Source qualification](SOURCE_QUALIFICATION.md)

![Evidence removal raises the score contrast in every stock checkpoint, while only 11 of 52 articles support the complete matched donor edits](../../../docs/demo/media/nq-upstream-stock.png)

[Vector figure](../../../docs/demo/media/nq-upstream-stock.pdf) · [Plot reproduction](plot_nq_upstream_stock.py)

## Evidence response before patching

Each presentation scores the same supplied answer tokens under teacher forcing. The table reports the per-article mean gold log likelihood in the sham prompt minus the mean in the witness-removed prompt. An interval resamples whole articles, keeping each article's worlds and fitted checkpoints paired. The registered adapter gate required a mean of at least +0.10 nats per token, a positive paired lower bound, and positive signs across fits and arm-age cells. It passed every check.

| Checkpoint condition | Sham minus removed, nats per answer token | 95% interval |
| --- | ---: | --- |
| Top-four linear, update 64 | +1.624 | [1.274, 2.008] |
| Top-four linear, update 256 | +1.594 | [1.257, 1.965] |
| Top-four SiLU, update 64 | +1.626 | [1.275, 2.010] |
| Top-four SiLU, update 256 | +1.593 | [1.256, 1.962] |
| Matched adapters, pooled | **+1.609** | **[1.266, 1.987]** |
| Untouched Llama, secondary reference | **+1.780** | **[1.355, 2.237]** |

The stock comparison establishes that this native prompt and answer score respond to the evidence edit. The untouched model also shows that this response can occur without a trained adapter. The displayed marginal intervals do not test the difference between the pretrained model and the fitted arms. Generation accuracy and the causal effect of any specific write are separate outcomes. [Untouched Llama result](base_reference/RESULT.md)

## Physical matching at the earlier question position

At the last question token after decoder block 16, we planned to replace the intact adapter write with an interpolation toward a removed or sham donor. That definition requires two independently interpolated writes to move the intact outgoing residual by comparable distances and have comparable radial cosines after BF16 addition.

| Requirement | Articles | 2K–4K / 4K–8K |
| --- | ---: | --- |
| Source-qualified | 52 | 26 / 26 |
| Minimum common target dose | 31 | |
| Both represented edits match in all 12 states | **11** | **6 / 5** |
| Registered requirement to score edits | **24** | **≥8 / ≥8** |

Among the 372 cells from the 31 dose-qualified articles, all were bracketed and had distinct edits. The norm criterion passed in 359 cells, the radial criterion in 326, and both in 322. Because all 12 cells must pass together for each article, that leaves 11 complete articles. The owner issued no edit plans and never computed answer scores after either donor edit. This is a development feasibility result. A separate publisher-train confirmation is unopened.

## Reproduction

The source capsule check completed as HPG job `54135535`. Real min/max-width canaries `54135786`, `54135787` and `54135788` passed exact passive, zero edit, self, row-isolation and future-token checks for the three fixed fits. Stock jobs `54136146`, `54136147` and `54136148` completed successfully on RTX Pro 6000 GPUs under UF-DSI or Joel Harley. The owner-only review completed as job `54136619`. Its aggregate SHA-256 is `272005bade6e12b9980f05ce39b7f15bc859d1d8bf0ba3b3469eafd016a2354a`. Per-article rows and private activation captures remain on HPG. [Source and runtime receipts](hpg/README.md) · [Review implementation](score/review_stock.py) · [Verified decoder reach](formal/DERIVATION.md)
