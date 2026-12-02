# E192 generated projection replay

This source-only stage inherits E186 and E182 code and source commitments. The new CUDA launcher accepts a model root and the two generated protocol and fixture pins.

```sh
sha256sum -c E192_STAGE.sha256
sha256sum -c INHERITED_E186.sha256
p=$(sha256sum PROJECTION_PROTOCOL.md | cut -c1-64)
f=$(sha256sum projection-cpu-fixture.json | cut -c1-64)
sbatch "$stage/projection_e192.sbatch" "$stage" "$model" "$p" "$f"
```

The CUDA process saves content-free aggregate receipts. It records three historical checkpoint assignments, three deterministic generated seeds and all three restored-key views. Six projection layouts separate exact shape/placement, dead-row value, and flattened-row-count controls. A separate run checks the arithmetic against the actual first-layer call in the historical layout, before attention. FP32 and BF16 aggregate discrepancies and same-shape repeats are reported independently. Timings are CUDA event microseconds for the isolated operations on the untouched original fixture.

```sh
python -B summarize_projection.py --run "$run" --terminal-sha "$terminal_sha" --output "$safe_summary"
```

Run the local generated fixture with the pinned NumPy, PyTorch and Transformers environment and the KAM source import path. It compares against scalar placement and intentionally alters one coordinate as a numerical control.

```sh
python -B fixture_projection.py --output fresh-cpu-fixture.json
cmp fresh-cpu-fixture.json projection-cpu-fixture.json
```
