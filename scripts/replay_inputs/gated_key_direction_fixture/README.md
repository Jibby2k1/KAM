# A zero-initialized direction gate and a parameter-matched temperature control

The directional arm blends each key toward SiLU and restores its norm. The control learns a scalar change in key scale. Each adds one trainable scalar per layer and starts at zero. The original queries, values, causal mask, and attention projections are shared.

The generated CPU tests preserve every BF16 key bit at zero, including signed zeros, and reproduce the original tiny attention output exactly in Float64. Both have nonzero scalar gradients while their original tensor gradients agree with the baseline. At nonzero gates the direction arm keeps key length and changes direction. The temperature arm changes length and leaves the key collinear. Six central-difference scalar checks and two independent future-token mutations pass.

Run the fixture against the original pinned projected-key wrapper.

```sh
shasum -a 256 -c E251_STAGE.sha256
PYTHONPATH=../tinystories_norm_restored_qk/source python3.11 -B fixture_gated_key.py
```

[Locked generated protocol](PROTOCOL.md) · [Expected fixture](generated-fixture.json) · [Exact starting identity and margin guard](../guarded_key_blend_lean/README.md)
