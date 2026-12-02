"""Replay both locked role joins using only generated scores, tokens and keys."""
from fractions import Fraction
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from e424_io import digest, encode, stable_json, write_new
import fixture_supplement_e433 as source_fixture
import grade_e445 as grade


def replace_doc(path, data):
    path.unlink()
    return write_new(path, encode(data))


def make_role(root, role, ancestry=None, *, strict_portability_failure=False):
    root.mkdir(mode=0o700)
    scope, provenance, key, _ = source_fixture.make_source(root)
    scope["prefix"] = {"test": "official-test", "dev": "official-development"}[role]
    key["role"] = provenance["role"] = role
    provenance["owner_key_sha256"] = replace_doc(root / "owner-key.json", key)
    scope["aggregate"] = replace_doc(root / "source.json", provenance)
    evidence = stable_json((root / "verifier.json").read_bytes())
    evidence.update(role=role, owner_key_sha256=provenance["owner_key_sha256"], aggregate_sha256=scope["aggregate"])
    scope["verifier"] = replace_doc(root / "verifier.json", evidence)
    offsets_doc = stable_json((root / "offsets.json").read_bytes())
    offsets_doc["role"] = scope["prefix"]
    meta_pin = replace_doc(root / "offsets.json", offsets_doc)
    fit_pin, fit_array, _, _, known, _, offsets = source_fixture.make_tokens(root, scope, meta_pin)
    held = root / "held.npz"
    with np.load(held, allow_pickle=False) as zip_data:
        carrier = {name: zip_data[name] for name in zip_data.files}
    carrier["query_tokens"][carrier["query_tokens"] == 5017] = 5016
    held.unlink()
    new_tokens = source_fixture.write_npz(held, **carrier)
    tokenfile = root / "held-token.json"
    token = stable_json(tokenfile.read_bytes())
    token["tokens_sha256"] = new_tokens
    pin = replace_doc(tokenfile, token)
    _, row = grade.inherited.template_keys(held.read_bytes(), token)
    bindings = (fit_pin, fit_array, pin, new_tokens, known, row, offsets)
    seals = source_fixture.make_seals(root, bindings, known) if ancestry is None else ancestry
    oldpin, oldarray, _, direct_scores, direct_ranks, _, _ = source_fixture.make_scores(root, scope, bindings, seals)
    # Use a separate historical numeric digest even though both fixtures share dimensions.
    if role == "dev":
        old_array_file = root / "e430-rank.npz"
        with np.load(old_array_file, allow_pickle=False) as zip_data:
            hist = {name: zip_data[name] for name in zip_data.files}
        hist["scores"] += .5
        old_array_file.unlink()
        oldarray = source_fixture.write_npz(old_array_file, **hist)
        old_receipt = root / "e430-rank.json"
        old = stable_json(old_receipt.read_bytes())
        old["ranking_sha256"] = oldarray
        oldpin = replace_doc(old_receipt, old)
    direct_file = root / "e433-rank.json"
    doc = stable_json(direct_file.read_bytes())
    doc.update(unknown_distinct_token_templates=0, parent_e430_rank_receipt_sha256=oldpin)
    direct_pin = replace_doc(direct_file, doc)

    cpu = np.stack((direct_scores, direct_scores, np.zeros_like(direct_scores), np.zeros_like(direct_scores)))
    if strict_portability_failure:
        # Fix one historically tied strict comparison without changing any ordinal.
        cpu[0, 0, 0] += .001
        cpu[1, 0, 0] += .001
    order = np.stack([grade.metrics.exact_ranks(lane, offsets) for lane in cpu])
    portability = grade.recompute_portability(cpu[0], direct_scores, order[0], direct_ranks, offsets)
    diagnostics = []
    singular = [float(k) for k in range(17, 0, -1)]
    for i, seed in enumerate(grade.metrics.SEEDS):
        note = {}
        for j, width in enumerate(grade.WIDTHS):
            change = float(abs(cpu[j, i] - cpu[0, i]).max())
            shift = 0. if j == 0 else 1.
            note[str(width)] = {"frobenius_residual_relative_to_full":
                                    math.hypot(*singular[width:]) / math.hypot(*singular),
                                "max_row_l2_shift": shift, "score_change_bound_for_unit_keys": 20. * shift,
                                "observed_max_abs_logit_change": change,
                                "observed_changes_within_normalized_bound": True}
        diagnostics.append({"seed": seed, "minimum_singular_value": 1., "width_diagnostics": note,
                            "singular_values_descending": singular})
    score_dir = root / "score"
    score_dir.mkdir(mode=0o700)
    array_pin = source_fixture.write_npz(score_dir / "ranking.private.npz", scores=cpu, ranked_ordinals=order,
                                         candidate_indptr=offsets)
    receipt = {"study": grade.SCORE_STUDY, "protocol_sha256": grade.PROTOCOL, "stage_sha256": source_fixture.BINDING,
               "role": scope["prefix"], "parent_e433_selection_sha256": seals[1], "parent_e433_rank_sha256": direct_pin,
               "parent_e430_rank_sha256": oldpin, "encoding_sha256": digest(role.encode()), "token_receipt_sha256": pin,
               "candidate_occurrences": int(offsets[-1]), "endpoints": len(offsets) - 1,
               "known_endpoints": len(offsets) - 1, "widths": list(grade.WIDTHS), "seeds": list(grade.metrics.SEEDS),
               "score_data_sha256": array_pin, "diagnostics_by_seed": diagnostics, "portability": portability,
               "no_gold_opened": True}
    sp = write_new(score_dir / "rank.safe.json", encode(receipt))
    files = dict(zip(("source_aggregate", "source_verifier", "e430_rank_receipt", "e430_rank_data",
                      "e433_rank_receipt", "e433_rank_data", "held_token_receipt", "held_tokens", "owner_offsets",
                      "owner_key", "score_dir"),
                     ("source.json", "verifier.json", "e430-rank.json", "e430-rank.npz", "e433-rank.json",
                      "e433-rank.npz", "held-token.json", "held.npz", "offsets.json", "owner-key.json", "score"),
                     strict=True))
    config = {"role": role, "e433_rank_sha256": direct_pin, "encoding_sha256": receipt["encoding_sha256"],
              "score_receipt_sha256": sp, **{name: str(root / value) for name, value in files.items()}}
    configpin = write_new(root / "inputs.json", encode(config))
    return scope, (oldpin, oldarray), seals, configpin, config, receipt


def run(root):
    test = root / "test"
    dev = root / "dev"
    test_data = make_role(test, "test")
    dev_data = make_role(dev, "dev", test_data[2])
    cases = {"dev": dev_data, "test": test_data}
    args = SimpleNamespace(stage_sha256=digest(b"owner generated"), score_stage_sha256=source_fixture.BINDING,
                           e430_selection=test / "e430-selection.json", e433_selection_sha256=test_data[2][1],
                           e433_selection_dir=test / "direct-fit", fit_token_receipt=test / "fit-token.json",
                           fit_tokens=test / "fit.npz", dev_inputs=dev / "inputs.json", test_inputs=test / "inputs.json",
                           dev_inputs_sha256=dev_data[3], test_inputs_sha256=test_data[3], output=root / "passed.json")
    seen = []
    reader = grade.original.read

    def record(path, *rest, **options):
        if path.name == "owner-key.json":
            assert {(role, "rank.safe.json") for role in grade.ROLES} <= set(seen)
        seen.append((path.parent.name if path.parent.name != "score" else path.parent.parent.name, path.name))
        return reader(path, *rest, **options)

    with patch.object(grade, "verify_stage"), patch.object(grade.original, "read", record), \
         patch.dict(grade.original.SOURCE, {role: row[0] for role, row in cases.items()}), \
         patch.dict(grade.inherited.PARENT_SCORE, {role: row[1] for role, row in cases.items()}), \
         patch.object(grade.inherited, "PARENT_SELECTION", test_data[2][0]):
        assert grade.owner(args, draws=500) == digest(args.output.read_bytes())
        out = stable_json(args.output.read_bytes())
        assert out["rank16_cpu_width_margin_passed"] and out["rank16_registered_portable_retention_passed"]
        assert out["portability_across_both_roles"]["query_seed_total"] == 80
        assert out["portability_across_both_roles"]["decisions"]["strict_exclusive_reversal"]["trials"] == 40
        report = out["roles"]["test"]["metrics"]
        assert report["strict_exclusive_reversal"]["widths"]["17"]["pooled"] == .95
        assert report["strict_exclusive_reversal"]["widths"]["8"]["pooled"] == 0.
        assert report["complete@5"]["widths"]["8"]["pooled"] == 1.
        expected = (Fraction(1, 1) + Fraction(2, 3) + Fraction(1, 2) + Fraction(2, 4)) / 4
        assert math.isclose(report["macro_average_precision"]["widths"]["8"]["pooled"], float(expected))
        assert out["roles"]["dev"]["rank16_registered_lower95_pp"] is None
        assert out["roles"]["test"]["rank16_registered_lower95_pp"] == dict.fromkeys(grade.PRIMARY, 0.)

        # A changed stored ordinal with a fresh digest must fail before either key.
        scorepath = test / "score" / "ranking.private.npz"
        with np.load(scorepath, allow_pickle=False) as zip_data:
            arrays = {name: zip_data[name] for name in zip_data.files}
        order = arrays["ranked_ordinals"]
        order[0, 0, [0, 1]] = order[0, 0, [1, 0]]
        scorepath.unlink()
        bad = source_fixture.write_npz(scorepath, **arrays)
        receipt = dict(test_data[5], score_data_sha256=bad)
        pin = replace_doc(test / "score" / "rank.safe.json", receipt)
        args.test_inputs_sha256 = replace_doc(test / "inputs.json", dict(test_data[4], score_receipt_sha256=pin))
        seen.clear()
        args.output = root / "rejected.json"
        try:
            grade.owner(args, draws=500)
        except ValueError as error:
            assert str(error) == "e445-stable-rank-array-parity"
        else:
            raise AssertionError("Resealed wrong stable order accepted")
        assert all(name != "owner-key.json" for _, name in seen) and not args.output.exists()

        test_copy = root / "test-perturbed"
        perturbed = make_role(test_copy, "test", test_data[2], strict_portability_failure=True)
        args.test_inputs = test_copy / "inputs.json"
        args.test_inputs_sha256 = perturbed[3]
        args.output = root / "conditional.json"
        with patch.dict(grade.original.SOURCE, {"test": perturbed[0]}), \
             patch.dict(grade.inherited.PARENT_SCORE, {"test": perturbed[1]}), \
             patch.object(grade.original, "read", reader):
            grade.owner(args, draws=500)
        conditional = stable_json(args.output.read_bytes())
        port = conditional["portability_across_both_roles"]
        assert port["max_logit_error_passed"] and port["top5_rank_agreement_passed"]
        assert port["decisions"]["strict_exclusive_reversal"]["agreements"] == 39
        assert port["decisions"]["complete@5"]["agreements"] == 80
        assert not port["portable_reproduction_passed"]
        assert conditional["rank16_cpu_width_margin_passed"]
        assert not conditional["rank16_registered_portable_retention_passed"]

    assert grade.pass_99(99, 100) and not grade.pass_99(98, 100)
    return {"generated_only": True, "both_roles_sealed_before_owner_keys": True,
            "exact_score_ranks_and_metric_denominators": True,
            "independent_exact_ap_for_descriptive_width": True,
            "portable_width16_and_registered_test_crossed_intervals": True,
            "rehashed_malformed_rank_rejected_before_owner_keys": True,
            "separate_strict_decision_portability_catches_stable_rank_pass": True,
            "no_native_access": True, "passed": True}


if __name__ == "__main__":
    with TemporaryDirectory() as scratch:
        print(encode(run(Path(scratch).resolve())).decode(), end="")
