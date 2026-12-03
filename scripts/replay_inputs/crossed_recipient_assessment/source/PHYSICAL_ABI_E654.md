# E654 crossed-recipient BF16 worker

This worker implements the frozen E649 intervention on the E632 stock Llama causal geometry. It binds the independently graded E644 assessment as the parent and reads only the independently sealed, token-only E654 source. The source owns both role assignments and the authorization to move from commissioning to assessment. The worker has no owner key argument. The included fixture uses generated BF16 bit patterns and mock model calls.

## Intervention

At absolute rows 45–58, keep each recipient's own state. For each physical source layout, subtract its same-view recipient activation from its opposite-world donor activation at that same absolute row. Add the resulting displacement to both recipient layouts using a common downscale for that source. A source layout can occupy the menu or neutral fragment at that absolute band. The arm names refer to the physical layout and band. The owner grader derives menu and neutral roles from that schema.

The E649 renderer tests the four registered target percentages in order. Each admitted row uses the same target across two source directions and two recipients. After BF16 rounding, exact integer arithmetic checks the norm ratio, each intended-direction cosine and each same-source chord. A zero-original or missed-match row retains the original bits in all four writes. Engagement is checked by absolute coordinate and by the eight frozen source strata before any scored arm. The hook verifies every host row before editing and every issued and off-band row after editing. It uses the original mask and positions at every call.

## Runtime and output

The inherited base path requires the exact E568 runtime, forced BF16 SDPA MATH, and the frozen Llama revision. Full-vocabulary parity and finite raw logits are checked before scoring. The first eight families supply two edited timing probes in each of the eight cells. Complete matching and independent geometric verification contribute once to the measured capture budget. The live projection must be below 1,800 seconds before role scoring.

| Role | Families | Capture calls | Technical calls | Score calls | Total B8 calls |
| --- | ---: | ---: | ---: | ---: | ---: |
| Commissioning | 64 | 128 | 128 | 128 | 384 |
| Assessment | 128 | 256 | 128 | 1280 | 1664 |

A complete worker writes owner-mode-0600 `technical.safe.json`, `score.safe.json` and `compact.private.npz`. The NPZ has one `menu_logits` array. Its dtype is little-endian float32, with values expanded exactly from BF16. The axis order is arm, family, recipient layout, mirror, query, world, ascending menu token ID. Assessment arm order is `baseline`, `early-source-early`, `early-source-late`, `late-source-early`, `late-source-late`. Commissioning has only `baseline`. Shapes are `[1,64,2,2,2,2,2]` and `[5,128,2,2,2,2,2]` for commissioning and assessment. A stopped worker returns a bounded reason without row data.

`technical.safe.json` commits original and issued treatment bits by cohort digest and records matching counts and guard envelopes. It gives original-source cosine counts and per-recipient, absolute-band and source-layout moments. `matching_timing` gives measured matching sum, maximum by family, and the 128-family extrapolation. The latter is included in the overall projection by construction.

The assembled stage must place source files under `source/` and list them in the top-level `E654_STAGE.sha256`. The independent source supplies `source_e654.py` and `E654_SOURCE.sha256`. The physical manifest binds only the files produced or inherited for this worker. The application accepts absolute paths, the assembled-stage and independent-source digest, blinded worker receipt digest, the pinned E644 aggregate, and inherited E568/E500/model paths. Assessment also requires an independently qualified commissioning grade.

## Replay

Run from this directory with Python 3.11 and NumPy.

```sh
shasum -a 256 -c E654_PHYSICAL.sha256
python3.11 -B fixture_physical_e654.py > /tmp/e654-physical-generated-replay.json
cmp physical-generated.safe.json /tmp/e654-physical-generated-replay.json
python3.11 -B run_e654.py --help
```

The fixture covers 448 issued vectors with independent rational checks, code-generated misses and signed zeros, corruption of an admitted write, original host replay and hook cleanup, both complete call plans, and compact score publication. It does not execute the physical Llama model or certify hardware projection, fidelity, or effect size.
