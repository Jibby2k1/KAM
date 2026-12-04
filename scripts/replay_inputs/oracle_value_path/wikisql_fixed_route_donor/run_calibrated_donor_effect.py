"""Run the fixed-route answer test after the independent BF16 fidelity gate."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

import run_calibrated_donor_fidelity as fidelity
import run_donor_exchange as original


STUDY = "kam-wikisql-development-fixed-route-calibrated-effect-worker-v1"
EFFECT_PROTOCOL_PIN = "f9777c127033e22bf200ae6ce5368f36924a0dbc8d05c44248948b0dd27d9231"
DOSE_FIDELITY_PIN = "b11a75aaef2082820df93e395ee749d0830d7c3760d3f2440876db195d93a0b9"
DOSE_CANARY_PIN = "2a755e7b0965a9b5f054f5237ab9e3c89575327a55786a10253b2eef233c0859"
COUNTS = (*fidelity.COUNTS, "executed_rows")
SEEDS = original.SEEDS


class RecordShamCounts:
    """Reuse the original blinded replay and retain the new sham census."""

    def __init__(self, hook):
        self.hook = hook
        self.mode = None
        self.counts = []
        self.fidelity = fidelity.FidelityCounts()

    def __getattr__(self, name):
        return getattr(self.hook, name)

    def start_exchange(self, case, recipient, donor, mode):
        self.mode = mode
        self.hook.start_exchange(case, recipient, donor, mode)

    def finish_exchange(self):
        audit = self.hook.finish_exchange()
        if self.mode == "sham":
            self.counts.append({key: sum(row[key] for row in audit.values()) for key in COUNTS})
            for row in audit.values():
                self.fidelity.add(row["method_strata"])
        return audit


def complete_census(records, issued, expected):
    controls = iter(issued)
    total = Counter(dict.fromkeys(COUNTS, 0))
    for record in records:
        if not record["eligible"]:
            continue
        for recipient in record["exchange"]:
            for cell in recipient:
                claimed = cell["post_projection"]
                if claimed is None:
                    continue
                exact = next(controls)
                if any(exact[key] != value for key, value in claimed.items()):
                    raise ValueError("the sham schedule changed its original per-cell dose census")
                cell["post_projection"] = exact
                total.update(exact)
    if next(controls, None) is not None:
        raise ValueError("a newly calibrated sham lacks an ordered replay cell")
    shape = expected["counts"]
    if dict(total) != (shape | {"executed_rows": shape["rotatable_rows"]}):
        raise ValueError("the effect-stage sham did not exactly reproduce prior represented dose counts")
    return dict(total)


def admit(args):
    held = original.stock.held
    held.pinned_bytes(args.effect_protocol, EFFECT_PROTOCOL_PIN)
    prior = json.loads(held.pinned_bytes(args.dose_fidelity_receipt, DOSE_FIDELITY_PIN))
    canary = json.loads(held.pinned_bytes(args.dose_canary_receipt, DOSE_CANARY_PIN))
    cases, archived, pins, _ = fidelity.admit(args)
    if (prior["decision"] != "calibrated_fidelity_pass" or prior["treatment_answer_projection_performed"] is not False
            or prior["answer_orientation_opened"] is not False or tuple(prior["fixed_seeds"]) != SEEDS
            or prior["calibrator_sha256"] != fidelity.CALIBRATOR_PIN or prior["canary_sha256"] != DOSE_CANARY_PIN
            or prior["calibrated_protocol_sha256"] != fidelity.CALIBRATED_PROTOCOL_PIN
            or prior["fixed_route_core_sha256"] != sha256(Path(fidelity.fixed.__file__).read_bytes()).hexdigest()):
        raise ValueError("the calibrated donor effect lacks its independent passing dose release")
    key = str(args.seed)
    if (any(prior[name] != pins[name] for name in ("geometry_manifest_sha256", "overlay_manifest_sha256",
                                                  "development_receipt_sha256", "held_band_receipt_sha256"))
            or prior["adapter_sha256_by_seed"][key] != pins["adapter_sha256"]
            or prior["source_checkpoint_sha256_by_seed"][key] != pins["source_checkpoint_sha256"]):
        raise ValueError("the passing dose cohort and current reader differ")
    return cases, archived, pins, canary if args.canary else prior["by_seed"][key]


def run(args):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from eval_kam_pretrained import next_logits
    from kam_direct_route_supervision import RUNS, load_updated
    from kam_query_window_flash import WindowAttention
    from native_intervene import exact_logits, raw_margins
    from residual_patch import write_json

    os.umask(0o077)
    cases, archived, pins, expected = admit(args)
    index = SEEDS.index(args.seed)
    if (os.environ.get("SLURM_ARRAY_TASK_ID") not in (None, str(index))
            or not torch.cuda.is_available() or "RTX PRO 6000" not in torch.cuda.get_device_name()):
        raise ValueError("calibrated donor effect requires the exact fixed-fit GPU assignment")
    if args.canary and args.seed != SEEDS[0]:
        raise ValueError("the effect canary replays the first fit at the same two source widths")
    filename = (f"calibrated-donor-effect-canary-{args.seed}.safe.json" if args.canary
                else f"calibrated-donor-effect-{args.seed}.private.json")
    output = args.stage / filename
    if output.exists() or output.is_symlink():
        raise FileExistsError("calibrated donor effect output already exists")
    if args.canary:
        cases, archived = fidelity.select_canary(cases, archived)
    with torch.inference_mode():
        _, identity, adapter, model, stack, projection, hook = load_updated(
            args.root, args.source, args.work, RUNS.index((args.seed, "endpoint")),
            fidelity.fixed.attention_type(WindowAttention, directional_control=fidelity.calibrated_control),
            position_train=True)
        if (adapter != pins["adapter_sha256"] or identity["source_checkpoint_sha256"] != pins["source_checkpoint_sha256"]
                or not exact_logits(projection, model.lm_head.weight[32:34])):
            raise ValueError("calibrated donor effect changed the pinned reader or A/B projection")

        def infer(tokens, mask):
            return next_logits(model, stack, tokens, mask, projection=projection)[0]

        def native():
            return sdpa_kernel(SDPBackend.FLASH_ATTENTION)

        observed = RecordShamCounts(hook)
        records = original.replay(cases, archived, infer, observed, raw_margins, exact_logits, native, "cuda")
        counts = complete_census(records, observed.counts, expected)
        methods = observed.fidelity.summary()["method_strata"]
        if any(group["counts"] != expected["method_strata"][name]["counts"] for name, group in methods.items()):
            raise ValueError("the effect-stage sham did not reproduce the independently verified method census")
    result = {
        "study": STUDY, "phase": "canary" if args.canary else "blind_exchange", "seed": args.seed,
        "array_index": index, "job_id": os.environ.get("SLURM_JOB_ID"), "paired_components": len(records),
        "eligible_components": sum(row["eligible"] for row in records),
        "layers": original.LAYERS, "worlds_per_case": original.WORLDS, "mirrors_per_world": original.MIRRORS,
        "protocol_sha256": EFFECT_PROTOCOL_PIN, "original_protocol_sha256": original.PROTOCOL_PIN,
        "dose_fidelity_receipt_sha256": DOSE_FIDELITY_PIN, "calibrator_sha256": fidelity.CALIBRATOR_PIN,
        "stock_logits_exact": True, "archive_stock_margins_exact": True, "self_logits_exact": True,
        "donor_values_equal_by_mirror": True, "outside_receiver_words_exact": True,
        "recipient_sender_values_exact": True, **pins,
    }
    if args.canary:
        result["canary_widths"] = [row["width"] for row in records]
        result["counts"] = counts
    else:
        result["records"] = records
    with TemporaryDirectory(prefix=".pending-calibrated-effect-", dir=args.stage) as temporary:
        buffered = Path(temporary) / filename
        write_json(buffered, result)
        os.link(buffered, output)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("root", "source", "work", "stage", "geometry-stage", "wire", "protocol", "geometry-protocol",
                 "development-receipt", "held-band-receipt", "edge-development-receipt", "archived-band-tape",
                 "overlay-stage", "calibrated-protocol", "technical-stop-receipt", "effect-protocol",
                 "dose-fidelity-receipt", "dose-canary-receipt"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("geometry-manifest-sha256", "overlay-manifest-sha256"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--canary", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
