"""Generated regression checks for checkpoint custody, acquisition selection, and inference."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import acquisition as acq


def paths():
    return {
        str(seed): {
            arm: {"new_nll": {str(i): -i * rate for i in acq.AGES},
                  "wiki_nll": {str(i): i * rate * 2 for i in acq.AGES},
                  "code_nll": {str(i): i * rate * 2 for i in acq.AGES},
                  "fit_s": {str(i): i * duration for i in acq.AGES}}
            for arm, rate, duration in (("kam", .00075, 2.), ("dot", .00125, 2.125))}
        for seed in (31, 37, 47)
    }


def select_fixture():
    records = paths()
    selection = acq.select(records)
    assert selection["age64_dev_competence"] and selection["matched_acquisition_available"]
    assert selection["matched_fit_time_available"] and selection["fit_time_budget_s"] == 128
    assert all(p == {"kam": 20, "dot": 12} for p in selection["matched_acquisition"].values())
    assert all(x["dot"]["age"] == 60 and x["kam"]["age"] == 64 for x in selection["matched_fit_time"].values())
    assert all(c["eligible"] and abs(c["beta"] - 2) <= 1e-14 for c in selection["directional_calibration"].values())
    # Development calibration responds to old loss, while ages remain frozen.
    records["31"]["kam"]["wiki_nll"] = dict.fromkeys(records["31"]["kam"]["wiki_nll"], .14)
    assert acq.select(records)["matched_acquisition"] == selection["matched_acquisition"]
    # One weak trajectory leaves the sealed fixed-age and time comparisons eligible.
    for i in acq.AGES:
        records["31"]["kam"]["new_nll"][str(i)] = -i * .0001
    immature = acq.select(records)
    assert not immature["matched_acquisition_available"] and immature["matched_acquisition"]["31"] is None
    assert immature["matched_fit_time_available"] and immature["age64_dev_competence"]
    return selection


def held_fixture(selection):
    lanes = list(selection["directional_calibration"].values())
    # No resampling uncertainty for a constant per-group/seed difference.
    new = np.empty((3, 2, 96))
    new[:, 0, :], new[:, 1, :] = .015, .016
    wiki = np.empty((3, 2, 24))
    wiki[:, 0, :], wiki[:, 1, :] = .010, .032
    code = np.empty((3, 2, 32))
    code[:, 0, :], code[:, 1, :] = .030, .038
    result = acq.held_stats(new, wiki, code, lanes, bootstrap_seed=834170)
    assert result["new_gain_equivalent"] and result["matched_gain_retention_effect"]
    # Domain mean is 50/50 despite the different group counts.
    np.testing.assert_allclose(result["old_change_by_arm"], (.020, .035), rtol=0, atol=1e-14)
    np.testing.assert_allclose(result["raw_retention_kam_minus_dot_95pct"], (-.015, -.015), atol=1e-14)
    np.testing.assert_allclose(result["adjusted"]["kam_minus_dot_95pct"], (-.013, -.013), atol=1e-14)
    new[:, 1, :] = .022
    mismatch = acq.held_stats(new, wiki, code, lanes, bootstrap_seed=834170)
    assert not mismatch["new_gain_equivalent"] and not mismatch["matched_gain_retention_effect"]
    narrow = [{**x, "observed_gain_range": [.014, .017]} for x in lanes]
    new[:, 0, :], new[:, 1, :] = .015, .011
    extrapolation = acq.held_stats(new, wiki, code, narrow, bootstrap_seed=834170)
    assert extrapolation["new_gain_equivalent"] and not extrapolation["matched_gain_retention_effect"]
    assert not extrapolation["adjusted"]["actual_gains_in_calibrated_range"]


def bootstrap_fixture():
    rng = np.random.default_rng(104357)
    groups = [rng.normal(size=(3, 2, size)) / 100 for size in (9, 7, 4)]
    fast = acq.held_stats(*groups, None, bootstrap_seed=98881, draws=128)
    gen = np.random.default_rng(98881)
    paired = gen.integers(0, 3, size=(128, 3))
    sources = [gen.integers(0, bank.shape[2], size=(128, bank.shape[2])) for bank in groups]
    gains, old = [], []
    for i, seeds in enumerate(paired):
        means = []
        for bank, cohort in zip(groups, sources, strict=True):
            dd = sum(float(bank[s, 0, j] - bank[s, 1, j]) for s in seeds for j in cohort[i])
            means.append(dd / (3 * len(cohort[i])))
        gains.append(means[0])
        old.append((means[1] + means[2]) / 2)
    np.testing.assert_allclose(fast["new_gain_kam_minus_dot_90pct"], np.quantile(gains, (.05, .95)), atol=1e-15)
    np.testing.assert_allclose(fast["raw_retention_kam_minus_dot_95pct"], np.quantile(old, (.025, .975)), atol=1e-15)


def isolation_fixture():
    import runner as r
    with TemporaryDirectory(prefix="kam-e176-generated-") as scratch:
        root = Path(scratch)
        panels = r.FIT_NAMES | r.HELD_NAMES
        admitted = {"source_phase": "admitted-after-exact-anchor-audit",
                    "source_protocol_sha256": r.sha(r.HERE / "PROTOCOL.md"), "held_model_outcomes_opened": False,
                    "panels": {k: {"rows": n, "groups": r.SOURCE_GROUPS[k], "targets": n * 512} for k, n in panels.items()}}
        admitted.update(dict.fromkeys(("anchor_tape_audit_passed", "old_anchor_document_family_audit_passed",
               "exact_no_local_prior_window_collisions", "exact_no_cross_panel_token_window_collisions",
               "fit_and_held_physically_separate", "independent_source_groups_only", "no_shared_known_author_ids"), True))
        pin = r.write(root / "data-seal.json", admitted)
        for name in r.FIT_NAMES:
            (root / f"{name}.npy").touch()
        r.admitted(root, "fit", pin)
        (root / "new-held.npy").touch()
        try:
            r.admitted(root, "fit", pin)
        except AssertionError as error:
            assert "physically separated" in str(error)
        else:
            raise AssertionError("Held tensor present in fit stage")
    assert r.config()["ages"] == list(acq.AGES)


if __name__ == "__main__":
    held_fixture(select_fixture())
    bootstrap_fixture()
    isolation_fixture()
    print("E176 generated fit eligibility, endpoint locks, grouped bootstrap and source isolation passed.")
