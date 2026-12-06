# Recompute the opened diagnostics

The archive includes the hashed checkpoint ledger, 12 training receipts, and 12 exact source-group score receipts. It contains aggregate data and no source documents or weights. HiPerGator GPU jobs 54409337 through 54409340 qualified, fit, sealed and scored the original batch. The checkpoints were selected using validation loss. On all arms and seeds the selected age equals final age, 1,048,576 supervised targets. One training receipt records each CUDA device.

From this directory, with NumPy and Matplotlib installed, run the commands below to aggregate the GPU receipts and reconstruct the two figures. The first command uses an empty writable output directory.

```sh
mkdir replay
tar -xzf opened-receipts.tar.gz -C replay
python summarize_joint.py replay replay/opened-summary.json
cmp replay/opened-summary.json opened-summary.json
python plots/plot_opened.py replay/opened-summary.json replay/joint-opened.png
python plots/plot_rank.py replay/soft-mass-hard-rank.png
```

The fit and scorer record how the archived receipts were produced. They use the tokenizer, bank, source tapes, and shared decoder of the earlier [subword source study](../subword_source_geometry/RESULT.md). The replay above uses compact receipts and does not rerun GPU training. To check the proofs in an environment with Lean and Mathlib 4.23.0, run the three Lean files with `-DwarningAsError=true`. Their `.audit` files record the standard axiom sets.

To reproduce the normalized direction comparison and course data, unpack the twelve per-fit receipts into an empty directory. These aggregates come from the CPU BF16 capture stage of HPG 54411557 on the fixed previously scored windows.

```sh
mkdir angular-replay
tar -xzf angular-receipts.tar.gz -C angular-replay
python plots/plot_angular.py angular-replay angular-replay/summary.json angular-replay/trajectories.png
cmp angular-replay/summary.json angular-summary.json
python plots/export_directions.py angular-replay angular-replay/view.json
```

The left panels compare all four matched architectures. The point clouds and viewer compare the primary pair of wider lexical and dot checkpoints. The CPU capture compares the raw geometry against the original GPU summary before analyzing normalized directions. The separately archived AngularScoreGeometry proof checks the interpretation of the concentration and common-direction statistics.

Recompute the fresh-source scorecard and the separate opened intervention from their aggregate receipts. Source capture, training and fresh scoring completed in HPG 54409823, 54409644 and 54409897. The final three-seed selector ablation completed in 54411999. Its first submission 54411783 stopped before writing results on a float32 additivity tolerance. The completed runs use float64 score arithmetic and report BF16 parity separately.

```sh
mkdir transfer-replay
tar -xzf transfer-receipts.tar.gz -C transfer-replay
python transfer/summarize.py transfer-replay transfer-replay/held.json
cmp transfer-replay/held.json transfer-summary.json
python summarize_shared.py transfer-replay/geometry/common transfer-replay/common.json
cmp transfer-replay/common.json common-direction-summary.json
python plots/plot_confirmation.py transfer-replay/held.json transfer-replay/common.json transfer-replay/confirmation.png
```
