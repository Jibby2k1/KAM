# Run the native value-withdrawal census on HiPerGator

The registered study examines only the physical opportunity to issue a matched edit. It reuses exact source and model commitments from the existing 2Wiki replay. The owner issuer reads the two archived source replicas in place, and the GPU worker reads the projected wire on HPG. The runner calls the backbone with vocabulary readout disabled. All candidate edits end at their own adapter projection. [Registered protocol](../PROTOCOL.md) · [Value-withdrawal derivation](../GEOMETRY.md)

## Stage and issue

Create the owner-only `kam_twowiki_native_write_opportunity_v1` root beneath the HPG UF-DSI project directory. Stage `PROTOCOL.md`, both launchers, the Python sources in the issuer and worker directories, and the exact archived 2Wiki native runtime. Place the Python files and launchers in the stage root. The previous score stage supplies `native_contract.py`, `reduce_native_forward.py`, `run_native_forward.py`, `native_scores.py`, `fit_probe_layout.py`, `run_fit_probe.py`, the archived-native tree and its `ARCHIVED_NATIVE.sha256`, and `fit-authority.json`. Include the pinned native observer helpers below. Compute `SOURCE.sha256` over the staged sources and record its digest independently. [Archived 2Wiki implementation](../../live_token_forward_geometry/TWOWIKI_NATIVE_IMPLEMENTATION.md) · [Exact sealed fit and panel procedure](../../live_token_forward_geometry/TWOWIKI_PANEL_CUSTODY.md)

- Shared observer, route observer and fixed-support read. [Native observer](../../live_token_even_route/native_write_observation.py) · [Route observer](../../live_token_even_route/route_observation.py) · [Fixed-support read](../../live_token_even_route/fixed_support_read.py)
- Native word-comparison helper. [Intervention module](../../live_token_even_intervention/even_intervention.py)

From the owner stage use the CPU launcher, an exact registered RTX PRO 6000 canary, then one independent RTX worker per fit. The wire and canary digests are acquired after their respective jobs finish. The randomized opaque wire stays on HPG.

    sbatch [CPU settings] issue.sbatch "$source_sha" "$protocol_sha"
    sbatch [one RTX setting] opportunity.sbatch "$source_sha" "$protocol_sha" "$wire_sha" canary
    sbatch [one RTX setting] --array=INDEX opportunity.sbatch "$source_sha" "$protocol_sha" "$wire_sha" fit "$canary_sha"

`INDEX` maps 0, 1 and 2 to the three fixed fits. Run the owner reducer after all three fit receipts and accounting records are authenticated. This stage reports only the preregistered physical funnel and matching summaries. [Issuer interface](../issuer/README.md) · [Worker and reducer interface](../worker/README.md)
