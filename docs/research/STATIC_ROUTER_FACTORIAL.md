# Does hard selection limit the static support adapter?

The fixed support-bank KAM adapter reads learned values at four addresses selected from 256 fixed keys. Its dot control reads earlier token states. The two arms therefore differ in both what they read and how they weight it. Keep the fixed dictionary and its copied initialization and compare exact top-four versus normalized all-256 weighting during both fit and inference. The dense weighting arm uses the same score and softmax dtypes, a float32 value contraction and the same output projection. All runs share the untouched frozen backbone and four adapter insertion points. [Fixed assignment ablation](FIXED_MEMORY_SUPPORT_ABLATION.md) · [Separate live-token crossover](LIVE_SELECTOR_TRAIN_INFERENCE.md)

For each seed, retrain hard and dense on the original three-domain 1,048,576-target exposure, with the same AdamW, learning rate `0.00008`, forward KL weight 0.5, initialization and number of steps. Track device time and peak training allocation at matched exposure. Reuse the original seed-matched dot checkpoints with their frozen identities. Compare both fit policies crossed with both inference policies on the 26 held-out GovReport and 26 held-out WikiText 4K windows, preserving 1,024 target positions per document. The original panels were used for prior hypothesis generation. Fixed seed plans and checkpoints are selected by design with no held-out hyperparameter search. [Exposure and original control](MATH_KL_TRANSFER.md)

The main effect compares the matched dense and hard cells, with a paired document-bootstrap interval. Require **at least 0.5% lower perplexity, an upper bound below zero, and agreement from at least two seeds on both corpora** before treating the result as a reason for a broader evaluation. Report the two off-diagonal effects and the interaction even if the main gate misses. Compare the retrained hard result with its original same-GPU endpoint and assess the matched dense cell against dot on these exact windows. The experiment addresses a fixed bank independently of how much the frozen backbone already incorporates history. [Runnable evaluator](../../scripts/eval_kam_static_router_factorial.py)

## Locked fit and read results

The six new fixed-bank checkpoints used the original training example order and parameter count in each seed. An evaluation manifest lookup failed after the fits saved and before any held-out score. The corrected evaluator reused all six checkpoint hashes and the unchanged test windows. Hard-fit native replay differed from the originally archived panel by **0.0012% on GovReport** and **0.0032% on WikiText**, in relative perplexity. Each fit took roughly 158 seconds with 35.1 GiB peak allocation.

| Fit → inference | GovReport PPL | WikiText PPL |
|---|---:|---:|
| Hard → hard | 5.8172 | 6.8545 |
| Hard → dense | 5.8560 | 6.8675 |
| Dense → hard | 5.8322 | 6.8705 |
| Dense → dense | 5.8375 | 6.8691 |
| Original paired dot | 5.8519 | 6.7613 |

Matched dense weighting was **0.349% [0.295%, 0.401%] worse** on GovReport and **0.213% [0.157%, 0.274%] worse** on WikiText. Every seed in both corpora favored matched top-four weighting. Switching hard-fit weights to dense inference hurt more on GovReport, **+0.668% [0.503%, 0.834%]**. Changing dense-fit weights to hard inference slightly improved GovReport and produced an uncertain shift on WikiText. This interaction shows the read rule and fit matter together. A dense fixed dictionary did not recover dot's WikiText performance. [Signed fitted and held-out outcomes](../../results/general_benchmarks_evidence_loss/static-router-factorial-summary.json) · [Fit and read accounting](../../results/general_benchmarks_evidence_loss/static-router-factorial-scheduling.txt)
