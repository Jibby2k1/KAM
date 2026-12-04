# Native same-rank training commissioning

**Pass at 32, 64, 2,048 and 8,192 generated tokens.** Seven HPG jobs completed successfully on single RTX PRO 6000 GPUs under Joel Harley or UF-DSI. Across 12 route/width trials, a zero update recreated each route's native BF16 adapter write and full final vocabulary logits bit for bit. All 15 SGD steps had finite, nonzero coefficient gradients. Every trial ended with changed BF16 effective weight words and changed final vocabulary logits. The untouched reader and frozen adapter operands passed the version and byte checks.

| Generated width | Routing | Slurm job | Account | Peak allocated / reserved GiB | Final BF16 weight words changed |
|---:|---|---:|---|---:|---:|
| 32 | Soft odd / top-four odd / top-four SiLU | 54253589 | Joel Harley | 15.049 / 15.180 | 206,473 / 212,610 / 212,518 |
| 64 | Soft odd / top-four odd / top-four SiLU | 54253589 | Joel Harley | 15.130 / 15.180 | 231,355 / 231,894 / 231,747 |
| 2,048 | Soft odd | 54254136 | Joel Harley | 19.422 / 19.787 | 212,408 |
| 2,048 | Top-four odd | 54254137 | Joel Harley | 19.422 / 19.787 | 215,924 |
| 2,048 | Top-four SiLU | 54254138 | UF-DSI | 19.422 / 19.787 | 215,855 |
| 8,192 | Soft odd | 54254796 | Joel Harley | 32.751 / 33.785 | 209,726 |
| 8,192 | Top-four odd | 54254797 | Joel Harley | 32.751 / 33.785 | 215,905 |
| 8,192 | Top-four SiLU | 54254798 | UF-DSI | 32.751 / 33.785 | 215,856 |

The trials used the untouched Llama 3 8B Instruct base and one block-16 adapter from seed 731201, top-four SiLU, update 256. They trained one \(64\times64\) FP32 coefficient matrix in the existing 64-dimensional output basis. Every route had its own stock reference, which preserves the same routing condition at zero coefficients. The three 2K jobs were admitted after the small receipt passed. Each 8K admission independently checked its own completed 2K predecessor and safe receipt. All seven scheduler jobs ended `COMPLETED`, exit `0:0`. The 96 GB GPU was below 34 GiB reserved at the measured 8K shape. These runs establish technical feasibility for generated batch-size-one input and one local adapter. Task learning and evidence use require separate data and controls. There were no startup fixes, queue cancellations or native job failures. No Bala GPU was requested.

## Reproducibility

The owner-private HPG directory is `/blue/uf-dsi/$USER/kam_same_rank_native_generated_v1`. The [prospect](PROSPECT.md) SHA-256 is `cb8eeda3d5c32aec8089de2f04f03b5b1b7a865953e9899d7ee1121175c82249`. The original source-manifest SHA-256 is `5779dbf23a26e7f9378bdf292218991ffc347b25480911c57e619d3817df207d` and [deployment manifest](deploy/DEPLOY.archive-hashes.txt) SHA-256 is `cd490c630a77a7ef5550bf3c19f0472cd155df5cc5af51e1fb2c1e445515b7d9`.

| Slurm job | Verified aggregate SHA-256 |
|---:|---|
| [54253589](receipts/54253589.safe.json) | `3926a23151dd8cbc67f29581a75a6dacd203b41264756340d38d1dcf19b0cb81` |
| [54254136](receipts/54254136.safe.json) | `6ab1b78c4d73fb8550d2e637247431787642e3019fadf49609ebfc2e8ff4a6ce` |
| [54254137](receipts/54254137.safe.json) | `f145e76afa39fe5f385cfbea6ac7aa5814931875110056ef9dfc47ec5910f68a` |
| [54254138](receipts/54254138.safe.json) | `915b60e08143a2c46fe9587d882da3bf8daa73e8490032ad8a2ecae1451eeb18` |
| [54254796](receipts/54254796.safe.json) | `be7b9d9c80fe3e1841a04dac1fa5bfe6882b7e957def4ba48f3c79c189afcd96` |
| [54254797](receipts/54254797.safe.json) | `c41521412a1e7649d6ccfac964beb2aa9ae525731778bce1f278c255e03450ba` |
| [54254798](receipts/54254798.safe.json) | `c5ad9597c026dc0cd27b2aa624d3c1155b3d0a78368aef24e31ee04d761bc76b` |

Each count is measured against `4096 × 64` effective weight words at stock. A final count after two updates measures the net word difference from stock. The measurements report native allocator peaks, with no latency comparison or claim about larger batches or multiple unfrozen sites.
