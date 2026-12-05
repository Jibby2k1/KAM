# The same calibrated memory helps frozen dot and KAM readers

On **262,144 ordinary WikiText bytes** from the 128 articles already used for the deterministic cache test, the final widened-dot model with the six-byte front improves from **1.78262** to **1.76893 nats per byte** after adding the calibrated cache. The registered gain of **0.01370 [0.01338, 0.01401]** exceeds the 0.005 margin and is positive in all three paired seeds. The whole-article interval with seeds held fixed is **[0.01193, 0.01549]**. Rotating the proposed letters instead increases loss by **0.01434 nats per byte** against native. Every comparison uses the same frozen neural weights. [Protocol](PROTOCOL.md) · [Learning trajectories](../../../../docs/demo/media/wiki-neural-cache-transfer.png)

| Final frozen base | Native NLL | With cache | Gain, nats/byte |
| --- | ---: | ---: | ---: |
| Six-byte widened dot | 1.78262 | 1.76893 | 0.01370 |
| Six-byte identity KAM | 1.79204 | 1.77809 | 0.01395 |
| Six-byte SiLU Q/K KAM | 1.78873 | 1.77492 | 0.01381 |
| GRU widened dot | 1.78660 | 1.77254 | 0.01406 |
| GRU identity KAM | 1.78907 | 1.77493 | 0.01415 |
| GRU SiLU Q/K KAM | 1.79227 | 1.77800 | 0.01427 |

All six final bases independently select the exact count-reference gate on validation. A single selected cache weight gives widened dot just **0.00233 [0.00213, 0.00253]** of gain. The count gate, which uses prefix length and the number of proposed next bytes, transfers stronger behavior without reading neural activations. On the publisher test subsample the adapted widened-dot model gains **0.01713**. These test roles reuse the sealed ordinary-cache panels. The count gate and neural gate are fitted only on publisher validation.

The cache mixture helps weaker checkpoints more. For widened dot with a six-byte front the gain at steps 256, 1,024, and 4,096 is **0.02301**, **0.01746**, and **0.01370**. The KAM and GRU paths follow the same pattern. The compatible explanation is that stronger base predictions leave less room for literal copying. This comparison establishes neither what the base learned about repeated words nor a longer-run rate law. The memory addition improves frozen prediction across both score families. Its end-to-end pretraining effect remains an open empirical question.

HiPerGator CPU job **54314034** pinned the source panels and input features. L4 array **54314035** completed all three seeds with successful exit codes, reconstructing the summed native loss from each per-byte run. Use `PYTHONPATH=. python neural_cache/neural_report.py neural_cache/rows.safe.json.gz result.json` from the parent study and compare with [the checked summary](summary.safe.json). The [panel manifest](panels.safe.json) and compressed receipts contain only hashes, calibration weights, and aggregate losses. [Mixture proof](../ordinary_cache/CacheMixture.lean)
