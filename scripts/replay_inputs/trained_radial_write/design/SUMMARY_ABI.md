# E697 pure owner summary interface

Use summary_e697.summarize(targets, logits, geometry_ok, diagnostics). It performs no filesystem or model operations. The caller must authenticate the exact held owner label roster only after sealing all model outputs and physical scope. The diagnostics assert audited provenance. The arithmetic code cannot reconstruct checkpoint or runner authenticity from arrays alone.

| Argument | Shape and order |
|---|---|
| targets | little-endian int64 [128,2,2], family, original then edited world, local entity then payload |
| logits | little-endian float32 [3,2,5,128,2,192], frozen seeds 791513/791543/791553, radial/dot, native/no_energy/refit/sham/lifted, family, world, original output index |
| geometry_ok | boolean [3,128,2], fixed radial geometry predicates, pre-gold decision per seed/family/world |
| diagnostics | exact dictionary below, verified by the operator from the sealed physical scope |

    study = "kam-e697-trained-radial-write-v1"
    status = "complete-physical-scope"
    source_locked = true
    all_three_pair_files_authenticated = true
    original_eager_fp32_b16 = true
    native_noop_bitwise = true
    lifted_probability_and_write_parity_checked = true
    sham_realized_norm_checked = true
    geometry_ok_audited = true

The checked flags certify completed audit, with failed eligible-dose or solver rows reflected in geometry_ok. Keep held labels physically separate from computation plans. A suppressed or missing arm cannot be represented as a completed experiment. Report scope hold if genuine numeric arm outputs or required provenance are incomplete. Whole-roster arm metrics outside the common geometry are descriptive, without the matched-dose interpretation. The complete raw shape leaves every native baseline available for the 128-family material competence gate. The exploratory stock-correct subset is reported separately and never defines the confirmatory effect.

The arithmetic checks the complete original-versus-lifted logits independently at the registered 2e-4 maximum error and reports the exact-bit view count. Native no-op parity has its own mandatory exact flag. The common label-free sample retains both worlds in all three radial models. Strict target margins use all 63 entity or all 127 payload alternatives within the declared output head. Exact ties are strict failures, and stable first-ID wins are visible separately. The paired alternative-code margin compares the two generated world targets without replacing the full-head primary.

The returned primary keys D1_native_minus_refit and D2_native_minus_sham report all-128 descriptive effects, common-family effects, per-seed means, simultaneous fixed-seed family bootstrap intervals, crossed family/seed sensitivity and scope status. The top decision is supported, practical_effect_excluded, unresolved or hold. A scope/data check can return only a hold and bounded reason. A passed data contract with failed competence or geometry returns completed aggregate metrics but holds the causal decision.

Local replay:

    python3.11 -B fixture_summary_e697.py
