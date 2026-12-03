"""Independent full-roster generated checks of E707 pooling and decisions."""

import json
import numpy as np

import summary_e707 as s
from fixture_response_e707 import fixture as algebra_fixture


def generated_case():
    rows = np.arange(s.FAMILIES)
    targets = np.zeros((s.FAMILIES,2,2), dtype="<i8")
    targets[...,0] = ((rows+7)%64)[:,None]
    targets[:,0,1] = (rows+11)%128
    targets[:,1,1] = (targets[:,0,1]+71)%128
    raw = np.full((len(s.SEEDS),len(s.ARMS),s.FAMILIES,2,192), -2, dtype="<f4")
    roster = (len(s.SEEDS),s.FAMILIES,2)
    geometry = np.zeros(roster, dtype=bool)
    for given, span in zip(geometry, (slice(0,48),slice(32,81),slice(76,128)), strict=True):
        given[span] = True
    geometry[0,-1,0] = True
    gradient = np.ones(roster, dtype=bool)
    validity = np.ones((len(s.SEEDS),len(s.DIRECTIONS),s.FAMILIES,2), dtype=bool)
    doses = np.ones((*validity.shape,2), dtype="<f8")
    rivals = np.empty(roster, dtype="<i8")
    expected = np.empty((len(s.SEEDS),s.FAMILIES,3), dtype=np.float64)

    for model, fam in np.ndindex(len(s.SEEDS),s.FAMILIES):
        terms = np.zeros(3, dtype=np.float64)
        for world in (0,1):
            label = targets[fam,world,1]
            fixed = (label+1)%128
            would_pass = (label+3)%128
            rivals[model,fam,world] = fixed
            raw[model,:,fam,world,64+fixed] = 0.
            raw[model,:,fam,world,64+label] = 2.
            canonical = float((fam+model+world)%5-2)/64
            grad = .375 + float((fam+model+world)%7)/64
            terms += np.array([canonical,grad,grad-canonical])/2
            for j,(a_minus,a_plus) in enumerate(s.SIGNED_ARMS):
                odd = (canonical, grad)[j] if j < 2 else (j-2)/64
                even = ((j+model+world)%5-2)/64
                raw[model,a_minus,fam,world,64+label] = 2.-odd+even
                raw[model,a_plus,fam,world,64+label] = 2.+odd+even
            raw[model,s.ARMS.index("probe_0_plus"),fam,world,64+would_pass] = 3.
        expected[model,fam] = terms
    raw[:,1] = raw[:,s.SIGNED_ARMS[0][1]]
    return targets, raw, geometry, {"realized_post_ov_norm": doses, "runner_up": rivals,
                                   "gradient_valid": gradient, "direction_ok": validity}, expected


def direct_empirical_cdf(effects, keep):
    pcg = np.random.Generator(np.random.PCG64(s.BOOTSTRAP_SEED))
    weights = pcg.multinomial(s.FAMILIES, [1/s.FAMILIES]*s.FAMILIES, size=s.DRAWS)
    accumulated = []
    for i, supported in enumerate(keep):
        owned = weights[:,supported]
        accum = np.sum(owned[...,None]*effects[i,supported],axis=1)
        accumulated.append(accum / owned.sum(axis=1,keepdims=True))
    sorted_points = np.sort(np.stack(accumulated).mean(axis=0),axis=0)
    just_indices = [int(np.ceil(s.DRAWS*q))-1 for q in s.QUANTILES]
    return sorted_points[just_indices].T


def main():
    assert algebra_fixture()
    targets, raw, geometry, aux, expected = generated_case()
    grade = s.summarize(targets, raw, geometry, s.DIAGNOSTICS, **aux)
    assert grade["status"] == "complete-aggregates"
    assert grade["decision"] == {"verdict": "supported", "headroom_supported": True,
                                 "radial_odd_equivalent_small": True}
    keep = geometry.all(axis=-1)
    assert list(grade["geometry"]["primary_matched_both_world_families_by_seed"].values()) == [48,49,52]
    manual = direct_empirical_cdf(expected, keep)
    for i,name in enumerate(s.PRIMARY):
        item = grade["primary_fixed_rival_odd_contrasts"][name]
        assert np.array_equal(item["interval"], manual[i])
        assert item["equal_seed_mean"] == np.mean([expected[j,allowed,i].mean() for j,allowed in enumerate(keep)])
    assert not np.logical_and.reduce(keep,axis=0).any()
    for counts in grade["all_roster_payload_competence"]["probe_0_plus"].values():
        assert counts["strongest_rival_changed_views"] == 256
        assert counts["strict_payload_views"] == 0
    assert grade["fixed_rival_finite_response"]["probe_0"]["odd"]["equal_seed_mean"] == 0
    assert grade["strongest_rival_finite_response"]["probe_0"]["odd"]["equal_seed_mean"] < 0

    invalid_dose = aux["realized_post_ov_norm"].copy()
    invalid_dose[0,1,0,1,0] = 0.9
    low = s.summarize(targets, raw, geometry, s.DIAGNOSTICS, **{**aux,"realized_post_ov_norm":invalid_dose})
    assert low["decision"]["verdict"] == "hold"
    assert low["geometry"]["label_free_base_both_world_families_by_seed"]["791513"] == 48
    assert low["geometry"]["physically_matched_radial_both_world_families_by_seed"]["791513"] == 48
    assert low["geometry"]["primary_matched_both_world_families_by_seed"]["791513"] == 47

    radial_failed = aux["direction_ok"].copy()
    radial_failed[0,0,0,1] = False
    assert s.summarize(targets, raw, geometry, s.DIAGNOSTICS,
                       **{**aux,"direction_ok":radial_failed})["reason"] == "invalid_direction_must_reuse_exact_refit"
    radial_norms = aux["realized_post_ov_norm"].copy()
    radial_norms[0,0,0,1,0] = 0.0
    fallback = raw.copy()
    fallback[0,s.SIGNED_ARMS[0][0],0,1] = raw[0,0,0,1]
    radial_out = s.summarize(targets, fallback, geometry, s.DIAGNOSTICS,
                              **{**aux,"direction_ok":radial_failed,"realized_post_ov_norm":radial_norms})
    assert radial_out["status"] == "complete-aggregates"
    assert radial_out["geometry"]["physically_matched_radial_both_world_families_by_seed"]["791513"] == 47

    sparse = np.zeros_like(aux["gradient_valid"])
    sparse[:,0] = True
    assert s.summarize(targets, raw, np.ones_like(geometry), s.DIAGNOSTICS,
                       **{**aux,"gradient_valid":sparse})["reason"] == "invalid_direction_must_reuse_exact_refit"
    sparse_raw = raw.copy()
    sparse_norm = aux["realized_post_ov_norm"].copy()
    sparse_valid = aux["direction_ok"].copy()
    sparse_valid[:,1] = sparse
    sparse_norm[:,1][~sparse] = 0
    for arm in s.SIGNED_ARMS[1]:
        sparse_raw[:,arm][~sparse] = raw[:,0][~sparse]
    sparse_result = s.summarize(targets, sparse_raw, np.ones_like(geometry), s.DIAGNOSTICS,
                                **{**aux,"gradient_valid":sparse, "direction_ok":sparse_valid,
                                   "realized_post_ov_norm":sparse_norm})
    assert sparse_result["inference"]["status"] == "zero_matched_denominator"
    assert sparse_result["decision"]["verdict"] == "hold"
    assert all(x["interval"] is None for x in sparse_result["primary_fixed_rival_odd_contrasts"].values())

    bad_rival = (aux["runner_up"]+1)%128
    assert s.summarize(targets, raw, geometry,s.DIAGNOSTICS,
                       **{**aux,"runner_up":bad_rival})["reason"] == "exact_fixed_refit_rival_ordinal"
    damaged = raw.copy()
    damaged[1,1,1,0,4] += .125
    assert s.summarize(targets, damaged, geometry,s.DIAGNOSTICS,
                       **aux)["reason"] == "radial_positive_stock_logit_parity"
    assert s.summarize(None,None,None,{**s.DIAGNOSTICS,"source_locked":1},
                       **aux)["reason"] == "unverified_physical_scope"

    assert s._decision([[0., .1],[.1,.2],[.1,.2]], keep)["verdict"] == "unresolved"
    assert not s._decision([[0., .1],[.1,.2],[.1,.2]], keep)["radial_odd_equivalent_small"]
    assert s._decision([[0., .09],[0.,.09],[.12,.2]], keep)["verdict"] == "practical_headroom_excluded"
    print(json.dumps({
        "scope": "generated-only", "study": s.STUDY, "draws": s.DRAWS,
        "endpoint_rival_can_change_without_changing_fixed_contrast": True,
        "matched_full_roster_cdf_checked_against_independent_reduction": True,
        "signed_norm_miss_and_sparse_gradient_control_checked": True,
        "exact_practical_boundary_checked": True,
        "baseline_and_native_replay_checks_passed": True,
        "both_types_of_invalid_direction_fallback_checked": True,
        "no_raw_outputs_emitted": True,
    }, sort_keys=True,separators=(",",":"),allow_nan=False))


if __name__ == "__main__":
    main()
