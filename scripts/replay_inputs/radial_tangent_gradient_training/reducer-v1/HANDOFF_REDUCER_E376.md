# E376 CPU reducer handoff

The reducer authenticates the frozen 50-cell fit before opening any per-cell development score file. Each terminal must match the fit-stage manifest, original E374 physical canary, E340 preparation and development receipts, exact fit and causal tape commitments, architecture, seed and recipe. The first complete pass verifies all four age scopes, initial or native weight parity, update engagement counts, and all ten complete native trajectory replays. The separate score pass checks the terminal SHA, exact pinned paired teacher denominator, and reconstruction of final late nMSE and both fixed affine factors.

Use the exact E376 training stage manifest f5e630489f8c62e9f5bb1e33ae0d1d29f9dd29260c9f1a9cfb01888d7cf47b6c.

## Local generated prerequisites

Run Python 3.10 or later. The reducer and fixture use only the standard library.

    shasum -a 256 -c E376_REDUCER.sha256
    python3.11 -B fixture_reduce_e376.py --output "$REPLAY"
    cmp "$REPLAY" E376_REDUCER_GENERATED.safe.json

The synthetic fixture checks the complete file contract and all registered 4,096 resamples in both architectures. It independently replays whole-episode and changing-weakest-factor resamples, and verifies radial-only, tangent-only, joint, strict equivalence-boundary and same-seed discordance cases. It rejects incomplete 50-cell rosters, wrong custody pins, wrong denominator order, invalid scan counts, and scores that fail to reconstruct their terminal aggregates. Terminal-only failures use a guarded reader to ensure score files remain unopened.

## Owner-local CPU reduction

Prepare an owner-only output directory distinct from the fit cell directory. Preserve all 50 original completed cells together under CELLS and pass their directory directly. The stage wrapper may invoke the following after scheduler completion.

    MANIFEST="$(sha256sum "$REDUCER/E376_REDUCER.sha256" | cut -d ' ' -f 1)"
    python3.11 -B "$REDUCER/reduce_e376.py" --prepared "$E340_PREPARED" \
      --parent-development "$E340_DEVELOPMENT" --canary "$E374_CANARY" \
      --cells "$CELLS" --output "$SAFE_AGGREGATE" \
      --stage-manifest-sha256 f5e630489f8c62e9f5bb1e33ae0d1d29f9dd29260c9f1a9cfb01888d7cf47b6c \
      --reducer-manifest-sha256 "$MANIFEST"

The CLI writes one new aggregate through exclusive creation and prints its SHA-256. Collect that aggregate only. Raw causal episodes and affine family arrays stay in the original fit cells. Aggregate telemetry retains hashes, fixed seed estimates, first and weakest affine factor results, and overall and final-segment engagement. The last segment covers optimizer updates 768 through 1535 and has no separate adjudication floor. The preregistered per-trajectory activity floor is applied independently in each architecture before a component interpretation.

The decision compares full decrease against native and both conditional additions of each component. The two component-specific additions must agree in at least four positive seeds. Reproduction has its separate four-seed requirement. Overlaps with the reproduction responders and across components are disclosed descriptively. Both complement 90% intervals must be strictly interior to the equivalence bounds. An exact-stage observed joint contribution can pass the two sets of harm gates even while both single-component explanations fail. The scope is the generated fixed E340 development domain and shared-dose policy.
