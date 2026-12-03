# E705 exact numeric replay

The package uses Python 3.11+ and the standard library. The frozen source
prospect is copied byte-for-byte from the experiment root. Its SHA-256 is
`c15cd39747738b5b4cf11d3df122e1c26d06ad9913ce81e546755c708ab9a403`.

```sh
shasum -a 256 -c E705_NUMERIC.sha256
python3.11 -B exact_e705.py > replay.safe.json
cmp replay.safe.json generated.safe.json
python3.11 -B verify_e705.py replay.safe.json > replay-independent.safe.json
cmp replay-independent.safe.json independent.safe.json
```

The primary runner forms each physical key pairing and intersects exact
strict sign half-lines in odds coordinates. It checks per-key base weights,
physical appearances, truth, near-endpoint alternatives, and adaptive
history replay. The separate verifier uses integer grid partitions and an
independent closed expression for the change in transferred probability.
It reconstructs all five held readout pools and the high-gap probe at
exact rational precision. The packages of general Lean theorems remain
separate from this finite generated calculation.

[Interpretation and statistics](RESULT.md) · [Exact result](generated.safe.json)
