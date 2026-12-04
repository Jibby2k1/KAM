"""Verify calibrated fixed-route donor doses without projecting treatment answers."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

import bf16_dose_calibration as calibration
import fixed_route_attention as fixed
import run_donor_exchange as original


HERE = Path(__file__).resolve().parent
STUDY = "kam-wikisql-development-fixed-route-calibrated-fidelity-v1"
CALIBRATED_PROTOCOL_PIN = "b685177fb70d5230f059ad9afefd9538a46dbe716ef6f6250ae2329758e4a218"
TECHNICAL_STOP_PIN = "9fd2787e7b1ea8161f0f69b9fda310c488cd076f73e17285ec70c478f0599694"
CALIBRATOR_PIN = "cc6d0bdb1b323efda7c1c0072f419d7ab8edbc36191f509ca5d99f9c7aee39d2"
ORIGINAL_RUNNER_PIN = "ac3872c8707b1dd246de2e94fbb818563fd21e9d32ac3770300b698a5240221b"
SEEDS, WORLD_COUNT, MIRROR_COUNT = original.SEEDS, original.WORLDS, original.MIRRORS
OFF_DIAGONALS = WORLD_COUNT * (WORLD_COUNT - 1)
METHODS = calibration.METHODS

SUPPORT = ("donor_changed_coordinates", "sham_changed_coordinates", "shared_changed_coordinates")
NORMS = ("dose_relative_error", "result_relative_error")
DIRECTIONS = ("abs_tangential_cosine", "radial_error_over_dose", "tangential_norm_ratio")
METRICS = SUPPORT + NORMS + DIRECTIONS
COUNTS = (
    "receiver_rows", "nonzero_rows", "zero_rows", "parallel_rows", "failed_rows", "rotatable_rows",
    "dose_matched_rows", "result_norm_matched_rows", "both_norms_matched_rows",
    "direction_eligible_rows", "distinct_from_donor_rows", "tangential_cosine_matched_rows",
    "radial_error_matched_rows", "tangential_norm_matched_rows", "direction_matched_rows",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_report_words(base, donor, edit, report):
    """Recheck all represented witnesses at the final write, before counting them."""
    shape = base.shape[:-1]
    flags = ("nonzero", "parallel", "rotated", "failed", "dose_matched", "result_norm_matched",
             "both_norms_matched", "distinct_from_donor")
    require(edit.shape == donor.shape == base.shape and edit.dtype == donor.dtype == base.dtype == torch.bfloat16
            and edit.device == base.device and bool(torch.isfinite(edit).all())
            and all(report[key].shape == shape and report[key].dtype == torch.bool for key in flags)
            and report["method"].dtype == torch.int64 and report["method"].shape == shape
            and all(report[key].shape == shape and bool(torch.isfinite(report[key]).all()) for key in METRICS),
            "calibrated control lost its finite represented row audit or BF16 layout")
    method = report["method"]
    require(bool(((0 <= method) & (method < len(METHODS))).all()), "unexpected calibrated control method")
    zero, parallel, failed = (method == code for code in (calibration.ZERO, calibration.PARALLEL, calibration.FAILED))
    rotatable = (calibration.IDEAL <= method) & (method <= calibration.RELOCATED)
    dry, wet, issued = (value.double() for value in (base, donor, edit))
    true_delta, issued_delta = wet - dry, issued - dry
    true_dose = fixed.row_norm(true_delta)
    radial_norm = fixed.row_norm(dry)
    axis = fixed.unit(dry, radial_norm)
    true_radial = (true_delta * axis).sum(dim=-1, keepdim=True)
    observed_radial = (issued_delta * axis).sum(dim=-1, keepdim=True)
    true_tangent = true_delta - true_radial * axis
    sham_tangent = issued_delta - observed_radial * axis
    true_tangent_norm = fixed.row_norm(true_tangent)
    sham_tangent_norm = fixed.row_norm(sham_tangent)
    nonzero = true_dose.squeeze(-1) > 0
    represented_parallel = nonzero & (radial_norm.squeeze(-1) > 0) & (
        true_tangent_norm.squeeze(-1) <= fixed.EPSILON * true_dose.squeeze(-1))
    require(torch.equal(~zero, nonzero) and torch.equal(report["nonzero"], nonzero)
            and torch.equal(report["parallel"], parallel) and torch.equal(parallel, represented_parallel)
            and torch.equal(report["rotated"], rotatable) and torch.equal(report["failed"], failed)
            and fixed.same_words(edit[zero | failed], base[zero | failed])
            and fixed.same_words(edit[parallel], donor[parallel]),
            "zero, parallel, represented rotation, or exact fallback disagrees with method census")

    dose_error = (fixed.row_norm(issued_delta) - true_dose).abs()
    donor_result = fixed.row_norm(wet)
    result_error = (fixed.row_norm(issued) - donor_result).abs()
    dose_match = (dose_error <= calibration.DOSE_RTOL * true_dose).squeeze(-1)
    result_match = (result_error <= calibration.DOSE_RTOL * donor_result).squeeze(-1)
    eligible = nonzero & ~parallel
    distinct = (edit != donor).any(dim=-1)
    tangential_cosine = (fixed.unit(sham_tangent, sham_tangent_norm)
                         * fixed.unit(true_tangent, true_tangent_norm)).sum(dim=-1).abs()
    radial_error = fixed.unit((observed_radial - true_radial).abs(), true_dose).squeeze(-1)
    tangent_ratio = fixed.unit(sham_tangent_norm, true_tangent_norm).squeeze(-1)
    tangential_match = tangential_cosine <= calibration.MAX_TANGENTIAL_COSINE
    radial_match = radial_error <= calibration.MAX_RADIAL_ERROR_OVER_DOSE
    tangent_norm_match = ((tangent_ratio >= calibration.MIN_TANGENTIAL_NORM_RATIO)
                          & (tangent_ratio <= calibration.MAX_TANGENTIAL_NORM_RATIO))
    both = nonzero & dose_match & result_match
    direction_pass = eligible & distinct & tangential_match & radial_match & tangent_norm_match & both
    calculated = (("dose_matched", dose_match), ("result_norm_matched", result_match), ("both_norms_matched", both),
                  ("distinct_from_donor", distinct), ("rotated", direction_pass))
    require(all(torch.equal(report[key], value) for key, value in calculated),
            "calibrated dose or direction flag differs from independent represented recheck")

    supports = ((base != donor).sum(dim=-1), (base != edit).sum(dim=-1),
                ((base != donor) & (base != edit)).sum(dim=-1))
    for name, value in zip(SUPPORT, supports, strict=True):
        require(torch.equal(report[name], value), "projected donor and control support audit disagrees")
    measured = supports + (fixed.unit(dose_error, true_dose).squeeze(-1),
                           fixed.unit(result_error, donor_result).squeeze(-1),
                           tangential_cosine, radial_error, tangent_ratio)
    require(all(torch.allclose(report[key].double(), value.double(), rtol=1e-10, atol=1e-12)
                for key, value in zip(METRICS, measured, strict=True)),
            "reported control geometry differs from the represented vector measurements")
    checks = (torch.ones_like(nonzero), nonzero, zero, parallel, failed, rotatable,
              nonzero & dose_match, nonzero & result_match, both, eligible, eligible & distinct,
              eligible & tangential_match, eligible & radial_match, eligible & tangent_norm_match, direction_pass)
    return method, checks, measured


def layer_strata(method, checks, measured):
    """Collapse a projected layer into finitely many scalar method strata."""
    # Keep both result and support aggregation next to the represented-word
    # check. No per-row report is retained after this function returns.
    stacked = torch.stack((method.double(), *(value.double() for value in (*checks, *measured)))).flatten(1).cpu()
    strata = {}
    for index, label in enumerate(METHODS):
        group = stacked[1:, stacked[0] == index]
        counts = dict(zip(COUNTS, group[:len(COUNTS)].sum(dim=1).long().tolist(), strict=True))
        if not counts["receiver_rows"]:
            continue
        stats = {}
        for key, values in zip(METRICS, group[len(COUNTS):], strict=True):
            eligible = (counts["direction_eligible_rows"] if key in DIRECTIONS
                        else counts["nonzero_rows"] if key in NORMS else counts["receiver_rows"])
            if key in DIRECTIONS:
                values = values[group[COUNTS.index("direction_eligible_rows")].bool()]
            elif key in NORMS:
                values = values[group[COUNTS.index("nonzero_rows")].bool()]
            if eligible:
                stats[key] = (eligible, float(values.sum()), float(values.min()), float(values.max()))
        strata[label] = {"counts": counts, "measurements": stats}
    return strata


def calibrated_control(base, donor, *, layer, receiver):
    edit, report = calibration.calibrate_bf16_sham(base, donor, layer=layer, receiver=receiver)
    strata = layer_strata(*verify_report_words(base, donor, edit, report))
    counts = Counter()
    for group in strata.values():
        counts.update(group["counts"])
    audit = {key: counts[key] for key in COUNTS}
    return edit, audit | {"method_strata": strata, "executed_rows": counts["rotatable_rows"]}


class FidelityCounts:
    def __init__(self):
        self.counts = {method: Counter(dict.fromkeys(COUNTS, 0)) for method in METHODS}
        self.measured = {method: {} for method in METHODS}

    def add(self, strata):
        for method, group in strata.items():
            require(method in METHODS and set(group["counts"]) == set(COUNTS)
                    and all(type(v) is int and v >= 0 for v in group["counts"].values())
                    and set(group["measurements"]) <= set(METRICS), "invalid aggregate calibrated method stratum")
            self.counts[method].update(group["counts"])
            for metric, (count, total, lower, upper) in group["measurements"].items():
                require(type(count) is int and count > 0 and all(map(math.isfinite, (total, lower, upper)))
                        and 0 <= lower <= upper, "invalid aggregate represented measurement")
                old_count, old_total, old_low, old_high = self.measured[method].get(metric, (0, 0., lower, upper))
                self.measured[method][metric] = (old_count + count, old_total + total, min(old_low, lower), max(old_high, upper))

    def summary(self):
        counts, methods = Counter(dict.fromkeys(COUNTS, 0)), {}
        for label, rows in self.counts.items():
            counts.update(rows)
            measures = {key: {"count": count, "mean": total / count, "minimum": low, "maximum": high}
                        for key, (count, total, low, high) in self.measured[label].items()}
            methods[label] = {"counts": dict(rows), "measurements": measures}
        nonzero = counts["nonzero_rows"]
        rates = {key.removesuffix("_rows") + "_fraction": counts[key] / nonzero if nonzero else None
                 for key in ("both_norms_matched_rows", "rotatable_rows", "direction_matched_rows")}
        return {"counts": dict(counts), "rates_over_nonzero_rows": rates, "method_strata": methods}


def check_native_rows(audit, receiver_rows, *, same_value):
    require(set(audit) == set(original.LAYERS), "calibrated forward missed a nominated layer")
    for row in audit.values():
        require(row["outside_words_exact"] is True and row["recipient_values_exact"] is True
                and row["receiver_rows"] == receiver_rows and row["self_exact"] is same_value,
                "calibrated forward changed a native write or causal recipient value")
        if not same_value:
            require(row["receiver_rows"] == row["zero_rows"] + row["nonzero_rows"]
                    and row["nonzero_rows"] == row["parallel_rows"] + row["failed_rows"] + row["rotatable_rows"]
                    and row["executed_rows"] == row["rotatable_rows"] == row["direction_matched_rows"],
                    "calibrated dose denominators do not cover the registered receiver rows")


def replay(cases, archived, infer, advance_without_readout, hook, margins, exact, native_context, device):
    held, development = original.stock.held, original.stock.development
    clean_logits, stock = held.clean_reference(cases, infer, margins, native_context, device)
    for baseline, historical in zip(stock, archived, strict=True):
        require([development.signed_margin_words(pair) for pair in baseline["worlds"]] == historical,
                "fresh ordinary stock changed archived answer margin words")
    counts = FidelityCounts()
    recipient_cases = exchange_cells = receiver_rows = 0
    with native_context(), hook.installed():
        for case, stock_words in zip(cases, clean_logits, strict=True):
            if not case["eligible"]:
                continue
            recipient_cases += 1
            batches = [held.mirror_batch(case, index, device) for index in range(WORLD_COUNT)]
            state = []
            for batch, native_words in zip(batches, stock_words, strict=True):
                hook.start_capture(case)
                captured_words = infer(*batch).detach().to("cpu", copy=True)
                state.append(hook.finish_capture())
                require(exact(captured_words, native_words), "capturing route operands changed native A/B words")
            width = (case["width"] - case["receiver"]) * MIRROR_COUNT
            for batch, recipient, native_words in zip(batches, state, stock_words, strict=True):
                hook.start_exchange(case, recipient, recipient, "self")
                self_words = infer(*batch).detach().to("cpu", copy=True)
                check_native_rows(hook.finish_exchange(), width, same_value=True)
                require(exact(self_words, native_words), "calibrated same-value replay changed native A/B words")
            for batch, recipient in zip(batches, state, strict=True):
                for donor in state:
                    if donor is recipient:
                        continue
                    hook.start_exchange(case, recipient, donor, "sham")
                    advance_without_readout(*batch)
                    audit = hook.finish_exchange()
                    check_native_rows(audit, width, same_value=False)
                    for row in audit.values():
                        counts.add(row["method_strata"])
                    exchange_cells += 1
                    receiver_rows += width * len(original.LAYERS)
            del state, batches
    summary = counts.summary()
    require(exchange_cells == recipient_cases * OFF_DIAGONALS
            and summary["counts"]["receiver_rows"] == receiver_rows,
            "the aggregate does not include all and only the registered ordered donor pairs")
    return summary | {"eligible_components": recipient_cases, "stock_components": len(cases),
                      "ordered_off_diagonal_cells": exchange_cells}


def admit(args):
    held = original.stock.held
    for path, pin in ((args.calibrated_protocol, CALIBRATED_PROTOCOL_PIN),
                      (Path(calibration.__file__), CALIBRATOR_PIN), (Path(original.__file__), ORIGINAL_RUNNER_PIN)):
        held.pinned_bytes(path, pin)
    stopped = json.loads(held.pinned_bytes(args.technical_stop_receipt, TECHNICAL_STOP_PIN))
    require(stopped["protocol_sha256"] == original.PROTOCOL_PIN
            and stopped["decision"]["status"] == "technical_fidelity_failed"
            and stopped["decision"]["evaluated"] is False and stopped["fidelity"]["passed"] is False
            and stopped["held_input_opened"] is False
            and all(value is True for value in stopped["native_exact_flags_attested_by_worker"].values()),
            "the exact prior technical stop did not authorize this dose-only replay")
    cases, archived, pins = original.admit(args)
    key = str(args.seed)
    require(len(cases) == stopped["counts"]["families"]
            and sum(case["eligible"] for case in cases) == stopped["counts"]["eligible_families"]
            and all(pins[k] == stopped[k] for k in ("geometry_manifest_sha256", "overlay_manifest_sha256",
                                                    "development_receipt_sha256", "held_band_receipt_sha256"))
            and all(pins[k] == stopped[prior][key] for k, prior in (
                ("archived_worker_tape_sha256", "archived_worker_tape_sha256_by_seed"),
                ("adapter_sha256", "adapter_sha256_by_seed"), ("source_checkpoint_sha256", "source_checkpoint_sha256_by_seed"))),
            "calibrated replay diverged from the first fixed-route reader or frozen source")
    return cases, archived, pins, stopped["fidelity"]["by_seed"][key]["receiver_rows"]


def select_canary(cases, archived):
    ranked = sorted((i for i, case in enumerate(cases) if case["eligible"]), key=lambda i: cases[i]["width"])
    require(len(ranked) >= 2 and cases[ranked[0]]["width"] != cases[ranked[-1]]["width"],
            "calibrated canary needs the two original eligible source widths")
    extremes = ranked[0], ranked[-1]
    return [cases[i] for i in extremes], [archived[i] for i in extremes]


def make_receipt(summary, *, phase, seed, index, job, pins):
    return {
        "study": STUDY, "phase": phase, "seed": seed, "array_index": index, "job_id": job,
        "layers": original.LAYERS, "mirrors_per_world": MIRROR_COUNT, "worlds_per_case": WORLD_COUNT,
        "original_protocol_sha256": original.PROTOCOL_PIN, "calibrated_protocol_sha256": CALIBRATED_PROTOCOL_PIN,
        "technical_stop_receipt_sha256": TECHNICAL_STOP_PIN, "calibrator_sha256": CALIBRATOR_PIN,
        "original_worker_sha256": ORIGINAL_RUNNER_PIN, "fixed_route_core_sha256": sha256(Path(fixed.__file__).read_bytes()).hexdigest(),
        "native_checks": {"archive_stock_words_exact": True, "stock_logits_exact": True, "self_logits_exact": True,
                          "donor_values_equal_by_mirror": True, "outside_receiver_words_exact": True,
                          "recipient_sender_values_exact": True},
        "thresholds": {"minimum_pooled_both_norms_fraction": .99, "minimum_pooled_rotatable_fraction": .95,
                       "relative_norm_tolerance": calibration.DOSE_RTOL,
                       "maximum_absolute_tangential_cosine": calibration.MAX_TANGENTIAL_COSINE,
                       "maximum_radial_error_over_dose": calibration.MAX_RADIAL_ERROR_OVER_DOSE,
                       "tangential_norm_ratio": (calibration.MIN_TANGENTIAL_NORM_RATIO, calibration.MAX_TANGENTIAL_NORM_RATIO)},
        **pins, **summary,
    }


def run(args):
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from eval_kam_pretrained import mixed_precision, next_logits
    from kam_direct_route_supervision import RUNS, load_updated
    from kam_query_window_flash import WindowAttention
    from native_intervene import exact_logits, raw_margins
    from residual_patch import write_json

    os.umask(0o077)
    cases, archived, pins, original_rows = admit(args)
    index = SEEDS.index(args.seed)
    require(os.environ.get("SLURM_ARRAY_TASK_ID") in (None, str(index)),
            "calibrated array assignment and endpoint seed differ")
    require(torch.cuda.is_available() and "RTX PRO 6000" in torch.cuda.get_device_name(),
            "calibrated donor fidelity requires the frozen HPG RTX PRO 6000")
    phase = "canary" if args.canary else "full"
    prefix = "fixed-route-calibrated-fidelity-canary" if args.canary else "fixed-route-calibrated-fidelity"
    filename = f"{prefix}-{args.seed}.safe.json"
    output = args.stage / filename
    if output.exists() or output.is_symlink():
        raise FileExistsError("calibrated fidelity output already exists")
    if args.canary:
        cases, archived = select_canary(cases, archived)
    with torch.inference_mode():
        _, identity, adapter, model, stack, projection, hook = load_updated(
            args.root, args.source, args.work, RUNS.index((args.seed, "endpoint")),
            fixed.attention_type(WindowAttention, directional_control=calibrated_control), position_train=True)
        require(adapter == pins["adapter_sha256"] and identity["source_checkpoint_sha256"] == pins["source_checkpoint_sha256"]
                and exact_logits(projection, model.lm_head.weight[32:34]),
                "calibrated replay changed the pinned reader or native stock A/B projection")

        def infer(tokens, mask):
            return next_logits(model, stack, tokens, mask, projection=projection)[0]

        def advance_without_readout(tokens, mask):
            # Exact uncached native backbone path used by next_logits. No
            # terminal projection is formed for the calibrated sham trajectory.
            positions = (mask.long().cumsum(-1) - 1).clamp_min(0)[:, -tokens.size(1):]
            stack.context(mask, False)
            with mixed_precision():
                model.model(input_ids=tokens, attention_mask=mask, position_ids=positions,
                            past_key_values=None, use_cache=False)

        def native():
            return sdpa_kernel(SDPBackend.FLASH_ATTENTION)

        summary = replay(cases, archived, infer, advance_without_readout, hook, raw_margins, exact_logits, native, "cuda")
    if not args.canary:
        require(summary["counts"]["receiver_rows"] == original_rows,
                "full calibrated receiver denominator differs from the original technical run")
    result = make_receipt(summary, phase=phase, seed=args.seed, index=index, job=os.environ.get("SLURM_JOB_ID"), pins=pins)
    with TemporaryDirectory(prefix=".pending-calibrated-fidelity-", dir=args.stage) as temporary:
        buffered = Path(temporary) / filename
        write_json(buffered, result)
        os.link(buffered, output)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("root", "source", "work", "stage", "geometry-stage", "wire", "protocol", "geometry-protocol",
                 "development-receipt", "held-band-receipt", "edge-development-receipt", "archived-band-tape",
                 "overlay-stage", "calibrated-protocol", "technical-stop-receipt"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("geometry-manifest-sha256", "overlay-manifest-sha256"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--canary", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
