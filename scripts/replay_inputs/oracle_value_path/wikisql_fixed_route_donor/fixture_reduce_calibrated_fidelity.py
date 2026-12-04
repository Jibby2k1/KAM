"""Generated-only checks for the calibrated donor safe-receipt reducer."""

from argparse import Namespace
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import reduce_calibrated_fidelity as safe


def digest(label):
    return sha256(label.encode()).hexdigest()


def write(path, document):
    raw = document if type(document) is bytes else (json.dumps(document, sort_keys=True, allow_nan=False) + "\n").encode()
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


def fake_method(label, count, coordinate_scale):
    values = dict.fromkeys(safe.COUNTS, 0)
    values["receiver_rows"] = count
    values["nonzero_rows"] = count if label != "zero" else 0
    measurements = {}
    if label in safe.ROTATIONS:
        for key in ("rotatable_rows", "dose_matched_rows", "result_norm_matched_rows", "both_norms_matched_rows",
                    "direction_eligible_rows", "distinct_from_donor_rows", "tangential_cosine_matched_rows",
                    "radial_error_matched_rows", "tangential_norm_matched_rows", "direction_matched_rows"):
            values[key] = count
        measured = (100 * coordinate_scale, 80 * coordinate_scale, 50 * coordinate_scale, .003, .001, .02, .01, 1.)
    elif label == "parallel":
        for key in ("parallel_rows", "dose_matched_rows", "result_norm_matched_rows", "both_norms_matched_rows"):
            values[key] = count
        measured = (10 * coordinate_scale, 10 * coordinate_scale, 10 * coordinate_scale, 0., 0., 0., 0., 0.)
    elif label == "failed":
        for key in ("failed_rows", "direction_eligible_rows", "distinct_from_donor_rows"):
            values[key] = count
        measured = (2 * coordinate_scale, 0, 0, 1., .35, .8, .9, 0.)
    else:
        values["zero_rows"] = count
        measured = (0,) * (len(safe.SUPPORT) + len(safe.NORMS) + len(safe.DIRECTIONS))
    for (name, needed), metric in zip(safe.metrics_for(values).items(), measured):
        if needed:
            measurements[name] = {"count": needed, "mean": float(metric), "minimum": float(metric), "maximum": float(metric)}
    return {"counts": values, "measurements": measurements}


def fake_summary(components, eligible, *, zero=10, parallel=4, failed=1, coordinate_scale=1):
    counts = {"zero": zero, "parallel": parallel, "failed": failed, "ideal": 100 - parallel - failed - 22,
              "bisected": 15, "finer": 1, "sparse": 3, "coordinate": 2, "relocated": 1}
    groups = {method: fake_method(method, counts[method], coordinate_scale) for method in safe.METHODS}
    totals = safe.sum_counts(group["counts"] for group in groups.values())
    return {"counts": totals, "rates_over_nonzero_rows": safe.rates(totals), "method_strata": groups,
            "eligible_components": eligible, "stock_components": components,
            "ordered_off_diagonal_cells": eligible * safe.WORLDS * (safe.WORLDS - 1)}


def fake_stop():
    return {"study": safe.V1_STUDY, "protocol_sha256": safe.ORIGINAL_PROTOCOL_PIN,
            "decision": {"status": "technical_fidelity_failed", "evaluated": False}, "held_input_opened": False,
            "margin": None, "switch": None, "same_answer": None,
            "native_exact_flags_attested_by_worker": dict.fromkeys(safe.V1_CHECKS, True),
            "counts": {"fixed_seeds": list(safe.SEEDS), "eligible_families": 48, "families": 48},
            "fidelity": {"passed": False, "global": {"receiver_rows": 330}, "by_seed": {
                str(seed): {"receiver_rows": 110, "nonzero_rows": 90 + fit} for fit, seed in enumerate(safe.SEEDS)}},
            **{k: digest(k) for k in safe.ORIGIN},
            **{f"{k}_by_seed": {str(seed): digest(f"{k}-{seed}") for seed in safe.SEEDS} for k in safe.BY_SEED}}


def reseal(args):
    lines = []
    for seed in safe.SEEDS:
        name = safe.receipt_name(seed)
        pin = sha256((args.stage / name).read_bytes()).hexdigest()
        lines.append(f"{pin}  {name}\n")
    args.receipt_manifest_sha256 = write(args.receipt_manifest, "".join(lines).encode("ascii"))


def rejects(args, text):
    try:
        safe.reduce(args)
    except ValueError as error:
        assert text in str(error), str(error)
    else:
        raise AssertionError(f"Expected rejection of {text}")


def generated_run(root):
    args = Namespace(stage=root / "stage", technical_stop_receipt=root / "v1.safe.json", canary=root / "canary.safe.json",
                     receipt_manifest=root / "scores.sha256", job_ids=["101", "104", "106"], canary_job_id="99")
    args.stage.mkdir()
    old = fake_stop()
    old_hash = write(args.technical_stop_receipt, old)
    with patch.object(safe, "TECHNICAL_STOP_PIN", old_hash):
        canary = safe.expected_identity(old, safe.SEEDS[0], "canary", "99") | fake_summary(2, 2, zero=6, parallel=2, failed=2)
        canary_hash = write(args.canary, canary)
        with patch.object(safe, "CANARY_PIN", canary_hash):
            for i, (seed, job) in enumerate(zip(safe.SEEDS, args.job_ids)):
                fitted = safe.expected_identity(old, seed, "full", job) | fake_summary(48, 48, coordinate_scale=i + 1)
                write(args.stage / safe.receipt_name(seed), fitted)
            reseal(args)
            result = safe.reduce(args)
            assert result["decision"] == "calibrated_fidelity_pass"
            assert result["original_nonzero_rows_by_seed"] == {str(seed): 90 + i for i, seed in enumerate(safe.SEEDS)}
            assert result["pooled"]["counts"]["nonzero_rows"] == 300
            assert result["pooled"]["rates_over_nonzero_rows"]["both_norms_matched_fraction"] == .99
            assert result["pooled"]["rates_over_nonzero_rows"]["rotatable_fraction"] == .95
            assert result["pooled"]["method_strata"]["sparse"]["measurements"]["donor_changed_coordinates"]["mean"] == 200.
            assert result["pooled"]["method_strata"]["sparse"]["support_intersection_to_union"] == 50 / 130
            assert result["pooled"]["fallback_receiver_rows_by_method"] == {"finer": 3, "sparse": 9, "coordinate": 6,
                                                                            "relocated": 3, "failed": 3}
            assert result["answer_orientation_opened"] is result["treatment_answer_projection_performed"] is False
            assert not any(key in json.dumps(result, allow_nan=False) for key in ('"records"', '"outcomes"', '"answers"', '"margins"'))

            target = args.stage / safe.receipt_name(safe.SEEDS[1])
            original = target.read_bytes()
            target.write_bytes(original + b" ")
            rejects(args, "independent commitment")
            target.write_bytes(original)

            def mutate(change, message):
                raw = json.loads(original)
                change(raw)
                write(target, raw)
                reseal(args)
                rejects(args, message)
                target.write_bytes(original)
                reseal(args)

            mutate(lambda r: r.update(array_index=0), "native, code, source, fit, phase, or job")
            mutate(lambda r: r.update(job_id="105"), "native, code, source, fit, phase, or job")
            mutate(lambda r: r.update(adapter_sha256=digest("wrong adapter")), "native, code, source, fit, phase, or job")
            mutate(lambda r: r["native_checks"].update(self_logits_exact=False), "native, code, source, fit, phase, or job")
            mutate(lambda r: r.update(fake_summary(48, 48, zero=9)), "receiver denominator")
            mutate(lambda r: r["method_strata"].pop("relocated"), "method census")
            mutate(lambda r: r["method_strata"]["sparse"]["measurements"]["shared_changed_coordinates"].update(maximum=800),
                   "overlap cannot exceed")
            mutate(lambda r: r.update(records=[]), "native, code, source, fit, phase, or job")

            for kwargs, failed_check in (({"failed": 2, "parallel": 3}, "both_norms_matched_at_least_99_percent"),
                                          ({"failed": 1, "parallel": 5}, "rotatable_at_least_95_percent")):
                revised = json.loads(original) | fake_summary(48, 48, **kwargs)
                write(target, revised)
                reseal(args)
                stopped = safe.reduce(args)
                assert stopped["decision"] == "calibrated_fidelity_miss"
                assert not stopped["pooled"]["fidelity_checks"][failed_check]


def main():
    with TemporaryDirectory(prefix="generated-calibrated-fidelity-owner-") as directory:
        generated_run(Path(directory))
    print("Generated calibrated-fidelity sealed custody, strata, and integer decision thresholds passed")


if __name__ == "__main__":
    main()
