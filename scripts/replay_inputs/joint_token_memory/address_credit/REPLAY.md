# Replay the address-credit results

HPG jobs 54410691, 54411206, 54411207, and 54411208 qualified, fit, sealed, and ran the opened comparisons. CPU job 54412947 prepared the successor source tape. The initial policy job 54413072 stopped on a missing module before creating a seal. Retry 54413575 created the seal and released only the registered address test 54413387. HPG 54414105 adds the original wider lexical checkpoints on the same data. Centered training-free qualification and development are in 54412789 and 54412790, with the paired diagnostic in 54413714. All GPU jobs were outside Bala.

From this folder, with NumPy and Matplotlib installed:

```sh
mkdir replay
tar -xzf address-receipts.tar.gz -C replay
python summarize.py replay/auxiliary replay/opened.json
cmp replay/opened.json opened-summary.json
python transfer/summarize_auxiliary.py replay/next_transfer replay/fresh.json
cmp replay/fresh.json transfer/auxiliary-summary.json
python transfer/summarize_wide.py replay/next_transfer replay/wider.json
cmp replay/wider.json transfer/wider-reference-summary.json
python centered/summarize_mechanism.py replay/centered/mechanism replay/centered.json
cmp replay/centered.json centered/mechanism-summary.json
python plot_credit.py replay replay/opened.json replay/training.png
python transfer/plot_fresh_credit.py replay/fresh.json replay/wider.json replay/fresh.png
python centered/plot_mechanism.py replay/centered.json replay/centered.png
```

The archive includes no checkpoints or raw source documents. The summarized controls use the exact checkpoint and source hashes in the archived seals. The arithmetic Lean checks use version 4.23.0 and the matching Mathlib with warnings treated as errors. The audit files report their dependencies.

CPU array 54414054 compares hard boundaries of three dot-family objectives on the same 32 opened hosts. Recompute with:

```sh
mkdir rank-replay
tar -xzf rank-geometry-receipts.tar.gz -C rank-replay
python plot_rank_geometry.py rank-replay rank-replay/summary.json rank-replay/rank.png
cmp rank-replay/summary.json rank-geometry-summary.json
```
