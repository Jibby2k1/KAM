# Reproduce the numerical checks

These CPU fixtures exercise the same update and accounting code used in [the online receiver comparison](../ONLINE_FISHER.md) and the probability calculations in [the two-candidate test](../BALANCED_CHANNEL.md). They use generated data. The HPG runs used private checkpoints and per-case records. The public aggregate files contain seed results, uncertainty and artifact digests.

From this directory, use Python 3.11 with NumPy, PyTorch and Matplotlib.

```sh
python3 fixture.py
python3 test_accounting.py
python3 test_rotation.py
python3 test_channels.py
python3 test_rewrite.py
python3 test_factor.py
python3 test_hit_geometry.py
python3 test_split_forecast.py
python3 test_credit.py
python3 verify_measures.py
python3 ../receiver_figures.py
python3 ../support_figure.py
python3 ../transfer_plane.py
python3 ../hit_curvature_figure.py
python3 research_tree_figure.py
```

The first test compares derivatives with dense categorical calculations and replays Adam. The second checks finite changes including misses and a deliberately incorrect observation. The third tests orthogonal changes of coordinates and signed permutations over 24 synthetic training steps. The fourth checks units, sign, bootstrap weights and candidate labels. The additional fixtures exercise [projection and removal](../RESIDUAL_TRANSPORT.md) on a known residual chain, [all eight recombinations](../SUPPORT_SPLIT.md) for every subset of seven tokens and [two curvature matrices](../HIT_CURVATURE.md) against independent autodiff objectives. The full-distribution fixture tests the [independent publisher forecast](../SPLIT_CONFIRM.md) on every outcome of 47 toy rows and rejects a deliberately corrupted miss probability. The aggregate check verifies the reported decompositions, training trajectories, derived contrasts and artifact links. The figures script reads the sibling public JSON results. The tree script writes a local copy using the rounded report inputs.

The exact rotation draws are in [BASES.json](BASES.json). The [generator](make_bases.py) uses PCG64 and positive-diagonal QR. The Lean files in the parent directory compile under Lean and Mathlib 4.23.0. From the root of a Mathlib checkout, run `lake env lean -DwarningAsError=true /path/to/MemoryTilt.lean` and repeat for `BalancedChannel.lean`, `FisherCoordinates.lean`, `ResidualTransport.lean`, `SupportSplit.lean` and `HybridShift.lean`. The associated audits record file hashes and the axioms of the checked results.

The [auxiliary training check](test_credit.py) verifies gradient identities and the restoration of parameters after comparing virtual Adam updates. See also the [generated calibration and product experiments](../odds_example/README.md).
