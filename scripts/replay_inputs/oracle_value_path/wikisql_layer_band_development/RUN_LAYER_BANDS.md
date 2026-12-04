# Replay the WikiSQL development layer bands

The worker evaluates the original 48 compact WikiSQL development families at
the three frozen endpoint fits. Its public admission uses the registered
layer-band prospect, the development all-layer aggregate, and the passing
public held all-layer aggregate. The worker reads no held per-case sources,
world orientations or outcomes. It opens the historical development geometry
to authenticate the registered sender and receiver positions.
[Layer-band prospect](../wikisql_edge_bundle/LAYER_BAND_LOCALIZATION.md) ·
[Development all-layer control](../wikisql_edge_bundle/edge-bundle.safe.json) ·
[Public held gate](../../wikisql_held_edge_source/held-flash-edge.safe.json)

## Stage and run

Use a new owner-only HPG run directory. Put `band_flash.py`,
`fixture_band_flash.py` and `band_flash.sbatch` in its root, together with
the prospect under its original name and the two public aggregates under
the names `edge-bundle.safe.json` and `held-flash-edge.safe.json`.
Copy `layer_band.py` from the original edge-bundle package into the stage.
Bind those files in a root-relative `SOURCE.sha256`.

The wrapper verifies the historical HPG runtime, compact source, residual,
pre-option and edge-bundle manifests. Each fit uses the earlier
`edge-bundle-SEED.private.json` from the owner-only edge stage and
`short_competence-SEED.private.json` from the original compact evaluation.
Their hashes must agree with the public development aggregate, as must the
source layout, owner geometry key, pre-option boundary and competence gate.
The wrapper uses the original RTX PRO 6000 software stack and checkpoints.

The canary covers the smallest and largest compact widths with all three
worlds and all 19 arms. Use the registered RTX resource flags while
respecting the current cluster allocations.

```sh
sbatch "${HPG_RTX_ARGS[@]}" "$STAGE/band_flash.sbatch" "$STAGE" canary
sbatch "${HPG_RTX_ARGS[@]}" --array=0-2 "$STAGE/band_flash.sbatch" "$STAGE" full
```

Submit the full array after the canary receipt
`layer-band-canary-731201.safe.json` passes. The wrapper checks that the safe
canary file exists. Its receipt contains technical checks and no outcomes.

## Worker tape

Each completed fit publishes one owner-only `layer-band-SEED.private.json`
after all 48 source components and exact replay checks succeed. Each ordered
case stores its ID, width, sender and receiver counts, and three indexed
worlds in the original development wire order. Every world stores raw B−A
margins for both original option orders and 32 zero-based layer audit rows
per arm. The grader keeps expected answers and source labels on its side.

The global arms are `native_stock`, `all_layer_cut` and
`all_layer_rotated_removal`. The four keys for each band are
`1-8.cut_band`, `1-8.rotated_band_cut`, `1-8.retain_band` and
`1-8.rotated_band_add_back` with the same suffixes for `9-16`, `17-24`
and `25-32`. Native attention recomputes each active arm's current
query, key and value reads. The edit splices only the registered receiver
suffix before the output projection. It retains the same mask and native
normalizer. Every active audit records the local reference and target,
realized displacement, radial and target cosines, and changed receiver
coordinates. The original geometry operator verifies all unregistered
receiver words.

Every hooked stock read must match an independently unhooked Flash pass at
both terminal A/B logit words and raw margin words. The three global arms
must reproduce the archived development controls exactly. The canary also
verifies same-value copies at all 32 layers in both cases and all three
worlds. Each full job repeats that same-value test for all three worlds of
its first frozen case. The CPU fixture verifies the worker interface on
invented BF16 tensors. Native CUDA behavior is checked by the HPG canary.
[Native worker](band_flash.py) · [Generated fixture](fixture_band_flash.py)
