# E167 · Matched AdamW update rotation

A generated CPU fixture verified a post-AdamW update that removes the positive first-order derivative on a separate guard batch. An angle-matched placebo controls for turning the proposed step. Each edited update matches the ordinary proposed L2 size and retains all original AdamW moments and counters. [Prospective native experiment](DESIGN.md) · [Frozen CPU protocol](protocol.json)

| Check | Generated result |
| --- | ---: |
| Paired KAM/dot seed and dtype cells | 12 |
| Matched policy trajectories | 36 |
| Actual AdamW advances | 432 |
| Committed target and placebo edits | 288 |
| Maximum post-cast relative update norm error | 2.02 × 10⁻⁸ |
| Maximum target–placebo angle-cosine difference at shared anchors | 1.52 × 10⁻¹⁰ |
| Maximum normalized guard dot product in magnitude after target edits | 8.75 × 10⁻⁹ |
| Bitwise unchanged optimizer counters and moments across each commit | 432/432 |

The fixture pairs the original KAM and dot residual adapters in FP32 and FP64 and uses nonzero restored AdamW state at age eight. The same-origin fixture matches raw moment tensors across all three arms. Later moment tensors can differ as the fitted branches encounter different gradients. The deterministic edge cases cover exactly zero steps or guards, nonpositive and almost collinear conflicts, degenerate placebo noise and nonfinite inputs. A two-dimensional quadratic gains one unit of finite guard loss despite a zero initial directional derivative. Arbitrary finite retention and language-model effects remain empirical. [Count-only receipt](generated-receipt.json)

The native stage remains prospective. It requires successful ordinary PG-19 development migration in E160, independent natural evidence that the registered E167 dose causes both adaptation and old-domain loss, verified disjoint guard and held sources, and a measured one-RTX-per-job budget. The true held evaluation compares guard projection to angle-matched placebo at a locked endpoint with ordinary AdamW and frozen absolute baselines. [Gates and finite-loss scope](DESIGN.md)

Replay on a CPU with PyTorch and Transformers, using the native adapter and KAM dependency source hashes from the attested E160 stage. Set the Python path to the corresponding repository snapshot and its scripts directory.

    shasum -a 256 -c protocol-lock.sha256
    PYTHONPATH="$SOURCE_REPO:$SOURCE_REPO/scripts" python -B fixture.py "$SCRATCH"
    cmp generated-receipt.json "$SCRATCH"

The independent replay matched every recorded value byte for byte on PyTorch 2.10.0. The package contains generated aggregates and source. It includes zero natural text, held outcomes, model tensors or scheduler actions. [Dependency hashes](dependency-source-sha256.txt)
