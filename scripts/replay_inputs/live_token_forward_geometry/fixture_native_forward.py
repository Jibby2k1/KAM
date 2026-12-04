"""Generated-only native wire, owner grading and tape integrity checks."""

from argparse import ArgumentParser, Namespace
import ast
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np

import native_contract as spec
import reduce_native_forward as reduce


def reject(call, *args):
    try:
        call(*args)
    except (ValueError, KeyError, OSError):
        return
    raise AssertionError("a changed generated input passed")


def write(path, value):
    payload = spec.canon(value)
    path.write_bytes(payload)
    path.chmod(0o600)
    return sha256(payload).hexdigest()


def label(i):
    return f"{i:064x}"


def generated_handoff():
    source = []
    for i in range(9):
        earlier = [301, 302, 303, 304] * (i + 1)
        candidate = {"gold": [10, 11, 12, 13], "foil": [20, 21, 22, 23], "null": [14, 15, 16, 17]}
        layouts = (("gold", "null", "foil"), ("foil", "gold", "null"))
        views, orders = [], []
        for gold_option, roles in enumerate(layouts):
            row = [*spec.HEADER, *earlier]
            masks = {}
            for role in roles:
                start = len(row)
                row.extend(candidate[role])
                masks[role] = list(range(start, len(row)))
            row.extend(spec.SUFFIX)
            views.append(row)
            orders.append({"gold_option": gold_option, "mask": masks})
        source.append(({"id": label(i), "presentations": views},
                       {"id": label(i), "family": label(i + 100), "cohort": "linked" if i == 3 else "unlinked", "orders": orders}))
    common = {"preflight_sha256": spec.PREFLIGHT_SHA256, "selection_lock_sha256": spec.SELECTION_LOCK_SHA256,
              "precision_protocol_sha256": spec.PRECISION_SHA256}
    wire = {"study": spec.WIRE, **common, "option_tokens": [32, 33], "rows": [entry[0] for entry in source]}
    owner = {"study": spec.OWNER, **common, "wire_sha256": sha256(spec.canon(wire)).hexdigest(),
             "rows": [entry[1] for entry in source]}
    handoff = {"study": spec.HANDOFF, "preflight_sha256": common["preflight_sha256"],
               "selection_lock_sha256": common["selection_lock_sha256"], "scope": {"pure_components_before_audit": spec.EXPECTED_MAX,
                                                                                    "pure_components_after_audit": {"linked": 1, "unlinked": 8}},
               "wire_sha256": owner["wire_sha256"], "owner_sha256": sha256(spec.canon(owner)).hexdigest(),
               "model_executed": False, "worker_contains_role_or_gold_labels": False}
    return handoff, wire, owner


def save_handoff(root, handoff, wire, owner):
    root.mkdir(mode=0o700)
    (root / "worker").mkdir(mode=0o700)
    (root / "owner").mkdir(mode=0o700)
    p = write(root / "handoff.safe.json", handoff)
    write(root / "worker/wire.private.json", wire)
    write(root / "owner/orientation.private.json", owner)
    return p


def tape(widths, truth, masks, *, supports_gold=True, tie_output=False):
    offsets = np.concatenate(([0], np.cumsum(widths, dtype=np.int32))).astype(np.int32)
    scores = np.zeros((offsets[-1], len(spec.LAYERS), spec.HEADS), dtype=np.float32)
    top = np.zeros((len(widths), len(spec.LAYERS), spec.HEADS, spec.TOP_K), dtype=np.int16)
    logits = np.zeros((len(widths), 2), dtype=np.float32)
    for i, (begin, end, mask) in enumerate(zip(offsets[:-1], offsets[1:], masks, strict=True)):
        gold, _, null = mask
        # All four highest represented scores tie. Physical native IDs are still unique.
        active = gold if supports_gold else null
        scores[begin + active, :, :] = 1
        top[i] = active
        if not tie_output:
            logits[i, truth[i]] = 2
    return {"offsets": offsets, "scores": scores, "top": top, "logits": logits}


def synthetic_receipts(path, handoff, wire, widths, authority, good, bad, job_template, marker_pin):
    pins, fits = {}, []
    for i, seed in enumerate(spec.SEEDS):
        worker = path / f"twowiki-native-{seed}"
        worker.mkdir(mode=0o700)
        job = str(1000 + i)
        claims = spec.common_receipt(seed, wire, handoff["wire_sha256"], marker_pin, marker_pin, widths)
        states = {}
        for arm in spec.ARMS:
            states[arm] = {}
            for age in spec.AGES:
                arrays = good if arm == spec.ARMS[1] and age == 256 else bad
                artifact = worker / f"{arm}-{age}.private.npz"
                np.savez(artifact, **arrays)
                artifact.chmod(0o600)
                states[arm][str(age)] = {"adapter_sha256": authority["fits"][str(seed)][arm]["checkpoints"][str(age)],
                                         "tape_sha256": sha256(artifact.read_bytes()).hexdigest()}
        claims.update(job_id=job, array_job_id="999", states=states)
        artifact = worker / "receipt.safe.json"
        terminal_pin = write(artifact, claims)
        log = path / f"{job}.txt"
        log.write_text(job_template.format(job=job, i=i))
        account_sha = sha256(log.read_bytes()).hexdigest()
        fits.append((str(seed), worker, terminal_pin, job, log, account_sha))
        pins[seed] = claims
    return fits, pins


def cutoff_ties(widths, masks):
    offsets = np.concatenate(([0], np.cumsum(widths, dtype=np.int32))).astype(np.int32)
    scores = np.full((offsets[-1], len(spec.LAYERS), spec.HEADS), -1, dtype=np.float32)
    top = np.empty((len(widths), len(spec.LAYERS), spec.HEADS, spec.TOP_K), dtype=np.int16)
    foil_alternative = top.copy()
    for ordinal, mask in enumerate(masks):
        first = offsets[ordinal]
        gold, foil, null = mask
        for layer in range(len(spec.LAYERS)):
            for head in range(spec.HEADS):
                order = np.roll(foil, layer + head)[:3]
                scores[first + order, layer, head] = [3, 2, 1]
                gold_key = gold[(layer + head) % len(gold)]
                null_key = null[(layer - head) % len(null)]
                scores[first + gold_key, layer, head] = 0.0
                scores[first + null_key, layer, head] = -0.0
                top[ordinal, layer, head] = [*order, gold_key]
                foil_alternative[ordinal, layer, head] = [*order, null_key]
    arrays = {"offsets": offsets, "scores": scores, "top": top, "logits": np.zeros((len(widths), 2), dtype=np.float32)}
    alternate = dict(arrays, top=foil_alternative)
    reduce.validate_tape(arrays, widths)
    reduce.validate_tape(alternate, widths)
    g = reduce.geometry(scores[:widths[0]], top[0], masks[0])
    n = reduce.geometry(scores[:widths[0]], foil_alternative[0], masks[0])
    assert g[:5] == n[:5] and g[5:8] == (1., 0., 1.) and n[5:8] == (0., 1., -1.)
    corrupted = dict(arrays, top=top.copy())
    # Substituting a valid cutoff tie for a key strictly above the cutoff is invalid.
    corrupted["top"][0, 3, 2, 2] = foil_alternative[0, 3, 2, -1]
    reject(reduce.validate_tape, corrupted, widths)
    zeros = np.array([[0., -0.]], dtype=np.float32)
    assert reduce.rank_words(zeros, -zeros) == (.5, 1.)


def heterogeneous_components(cohorts):
    shape = (len(spec.SEEDS), len(spec.ARMS), len(spec.AGES), len(cohorts), len(reduce.METRICS))
    values = np.zeros(shape, dtype=np.float64)
    direct = reduce.METRICS.index("gold_vs_null_auc")
    family = np.arange(len(cohorts))
    contrast = ((family + 1)[None, :] * np.array([[1], [3], [-2]])) / 256
    values[:, 0, 0, :, direct] = .5
    values[:, 0, -1, :, direct] = .5 + family / 128
    values[:, 1, 0, :, direct] = .25 + family / 128
    values[:, 1, -1, :, direct] = .25 + 2 * family / 128 + contrast
    rng = np.random.Generator(np.random.PCG64(spec.DRAW_SEED))
    estimates = reduce.estimate(values, cohorts, count=400)
    assert spec.canon(estimates) == spec.canon(reduce.estimate(values, cohorts, count=400))
    component_values = contrast.mean(axis=0)
    for cohort in ("unlinked", "linked"):
        indices = np.flatnonzero(cohorts == cohort)
        draws = rng.choice(indices, size=(400, len(indices)))
        expected = component_values[indices].mean()
        interval = np.quantile(component_values[draws].mean(axis=1), (.025, .975))
        got = estimates[cohort]["contrasts"]["endpoint_interaction"]["paired_fits_mean"]["gold_vs_null_auc"]
        np.testing.assert_allclose(got["mean"], expected, atol=1e-15)
        np.testing.assert_allclose(got["paired_component_95_interval"], interval, atol=1e-15)


def tests(out):
    handoff, wire, owner = generated_handoff()
    first, second = out / "first", out / "second"
    release_sha = save_handoff(first, handoff, wire, owner)
    assert release_sha == save_handoff(second, handoff, wire, owner)
    reject(reduce.admit_handoffs, first, first, release_sha)
    admitted, blind, widths = reduce.admit_handoffs(first, second, release_sha)
    assert admitted == handoff and blind == wire
    assert spec.extreme_ordinals(widths) == (0, 1, 16, 17)
    assert spec.run_geometry(widths)["plain_forwards_per_checkpoint"] == 4
    changed = deepcopy(wire)
    changed["rows"][0]["family"] = "hidden-label"
    reject(spec.check_wire, changed)
    changed = deepcopy(wire)
    changed["rows"][0]["presentations"][1] = changed["rows"][0]["presentations"][0]
    reject(spec.check_wire, changed)
    changed = deepcopy(wire)
    changed["rows"][0], changed["rows"][1] = changed["rows"][1], changed["rows"][0]
    reject(spec.check_wire, changed)
    changed = deepcopy(wire)
    changed["rows"].pop()
    reject(spec.check_wire, changed)
    changed = deepcopy(wire)
    changed["selection_lock_sha256"] = label(1000)
    reject(spec.check_wire, changed)

    cohorts, truth, masks = reduce.owner_masks(first, second, admitted, blind)
    assert list(truth) == [0, 1] * 9 and (cohorts == "unlinked").sum() == 8
    cutoff_ties(widths, masks)
    heterogeneous_components(cohorts)
    good = tape(widths, truth, masks)
    bad = tape(widths, truth, masks, supports_gold=False, tie_output=True)
    reduce.validate_tape(good, widths)
    reduce.validate_tape(bad, widths)
    for invalid in ("duplicate", "wrong_top", "offset", "nonfinite"):
        corrupt = {key: arr.copy() for key, arr in good.items()}
        if invalid == "duplicate":
            corrupt["top"][0, 0, 0, 0] = corrupt["top"][0, 0, 0, 1]
        if invalid == "wrong_top":
            corrupt["top"][0, 0, 0, 0] = 0
        if invalid == "offset":
            corrupt["offsets"][1] += 1
        if invalid == "nonfinite":
            corrupt["scores"][0, 0, 0] = np.nan
        reject(reduce.validate_tape, corrupt, widths)
    chance = np.zeros((3, 16))
    assert reduce.rank_words(chance, chance) == (.5, 1)
    g_values = reduce.family_values(good, truth, masks)
    b_values = reduce.family_values(bad, truth, masks)
    assert np.all(g_values[:, reduce.METRICS.index("gold_vs_null_auc")] == 1)
    assert np.all(b_values[:, reduce.METRICS.index("gold_vs_null_auc")] == 0)
    assert np.all(b_values[:, reduce.METRICS.index("strict_both_order_accuracy")] == 0)
    assert np.all(g_values[:, reduce.METRICS.index("strict_both_order_accuracy")] == 1)
    scores = np.array([[0.5, 1.0, 2.0], [-0.5, 0.5, 3.0]])
    base_rank = reduce.rank_words(scores, scores + .1)
    assert base_rank == reduce.rank_words(np.exp(scores), np.exp(scores + .1))

    identity = {"fits": {str(seed): {arm: {"checkpoints": {str(age): label(900 + age) for age in spec.AGES}}
                                     for arm in spec.ARMS} for seed in spec.SEEDS}}
    marker = out / "frozen.txt"
    marker.write_bytes(b"generated fixture only")
    marker_pin = sha256(marker.read_bytes()).hexdigest()
    refs, pins = synthetic_receipts(out, handoff, wire, widths, identity, good, bad,
                                     "{job}|COMPLETED|0:0|cpu=4,gres/gpu=1,node=1|uf-dsi|hpg-default\n", marker_pin)
    forged = deepcopy(pins[spec.SEEDS[0]])
    forged["every_checkpoint_width_extreme_observed_scores_and_top_words_repeat"] = False
    reject(reduce.verify_report, forged, spec.SEEDS[0], "1000", handoff, wire, widths, identity, marker_pin, marker_pin)
    duplicate = [refs[0], refs[0], refs[2]]
    reject(reduce.admit_all_tapes, duplicate, handoff, wire, widths, identity, marker_pin, marker_pin)
    tapes, accounts = reduce.admit_all_tapes(refs, handoff, wire, widths, identity, marker_pin, marker_pin)
    assert len(tapes) == 24 and set(accounts) == set(spec.SEEDS)
    values = np.array([[[reduce.family_values(tapes[seed, arm, age], truth, masks) for age in spec.AGES]
                        for arm in spec.ARMS] for seed in spec.SEEDS])
    answer = reduce.estimate(values, cohorts, count=200)
    assert set(answer) == {"linked", "unlinked"}
    for cohort in answer.values():
        decision = cohort["contrasts"]["endpoint_interaction"]["paired_fits_mean"]["gold_vs_null_auc"]
        assert decision == {"mean": 1., "paired_component_95_interval": [1., 1.]}
    report = out / "result.json"
    args = Namespace(out=report, protocol=marker, protocol_sha256=marker_pin, source_manifest=marker, source_manifest_sha256=marker_pin,
                     fit_authority=None, panel=(first, second, release_sha), fit=refs)
    with patch.object(spec, "fit_authority", return_value=identity), patch.object(spec, "check_protocol"):
        reduce.reduction(args)
    result = spec.read_json(report, sha256(report.read_bytes()).hexdigest())
    assert result["decisions"] == {"directional_positive": True, "excludes_positive_target": False,
                                   "positive_target_lower_bound": True}
    assert result["validated_view_snapshots"] == len(widths) * 24 and not result["private_rows_exported"]
    for source_row in wire["rows"]:
        assert source_row["id"] not in report.read_text()
    # Direct site corruption cannot be dismissed by a separate fit meeting the effect target.
    bad_path = refs[0][1] / f"{spec.ARMS[0]}-{spec.AGES[0]}.private.npz"
    with bad_path.open("ab") as outp:
        outp.write(b"wrong bytes")
    reject(reduce.admit_all_tapes, refs, handoff, wire, widths, identity, marker_pin, marker_pin)
    args.out = out / "must-not-exist.json"
    with patch.object(spec, "fit_authority", return_value=identity), patch.object(spec, "check_protocol"), \
            patch.object(reduce, "owner_masks") as forbidden:
        reject(reduce.reduction, args)
        forbidden.assert_not_called()
    assert not args.out.exists()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.parse_args()
    directory = Path(__file__).resolve().parent
    ast.parse((directory / "run_native_forward.py").read_text())
    spec.check_protocol(directory, directory / "TWOWIKI_NATIVE_PROTOCOL.md", spec.NATIVE_PROTOCOL_SHA256)
    assert len(spec.archived_module_files(directory)) == 27
    with tempfile.TemporaryDirectory(prefix="generated-2wiki-native-") as temp:
        with patch.object(spec, "FROZEN_COUNTS", {"linked": 1, "unlinked": 8}):
            tests(Path(temp))
    print("Generated blind-tape, exact native membership, mirrored rank, accounting, and release-gate checks passed.")


if __name__ == "__main__":
    main()
