"""Generated receipt, custody, parity and max-centered selection checks."""

from argparse import Namespace
from hashlib import sha256
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import reduce_layer_band as r


PAIRS = 4


def pin(label):
    return sha256(str(label).encode()).hexdigest()


def write(path, value):
    raw = value if isinstance(value, bytes) else json.dumps(value, allow_nan=False, sort_keys=True).encode()
    path.write_bytes(raw)
    path.chmod(0o600)
    return sha256(raw).hexdigest()


def owner_label(i):
    order = r.WORLDS[i % 3:] + r.WORLDS[:i % 3]
    factual = [0, 1] if i % 2 == 0 else [1, 0]
    return {"id": pin(f"generated-row-{i}"), "family": pin(f"generated-family-{i}"),
            "worlds": [{"role": role, "expected": factual[::-1] if role == "changed" else factual}
                       for role in order],
            "geometries": {"aligned_short": {"width": 640, "question_start": 550, "query_rows": [639],
                                              "native_eligible": True, "evidence_blocks": [0, 1],
                                              "foil_blocks": [2, 3, 4], "gold_span": [80, 83]}}}


def active_audit(action):
    if action == "native":
        return {"action": "native"}
    cut = action == "cut"
    scale = math.sqrt(20 * r.HEADS * r.HEAD_WIDTH)
    issued = [1.0, 0.0] if cut else [1.02, 0.0]
    data = {"selected_rows": 20, "raw_l2": [1., 0.], "issued_l2": issued,
            "raw_rms": [1. / scale, 0.], "issued_rms": [issued[0] / scale, 0.],
            "raw_radial_cosine": [.4, None], "issued_radial_cosine": [.4, None],
            "cosine_to_target_delta": [1.0 if cut else 0., None],
            "changed_heads_by_receiver": [[3, *([0] * 19)], [0] * 20],
            "changed_receiver_rows": [1, 0], "changed_coordinates": [24, 0],
            "within_one_percent_raw_norm": [cut, True]}
    if not cut:
        data.update({"donor_result_norm": [2., 3.], "sham_result_norm": [2.04, 3.],
                     "within_one_percent_result_norm": [False, True],
                     "result_norm_compatible_in_real_geometry": [True, True]})
    return {"action": action, "reference": "F0" if action == "rotate_add_back" else "F",
            "target": "F" if action == "rotate_add_back" else "F0", "unregistered_receiver_words_exact": True,
            "geometry": data}


def gold_values(i, s, role):
    all_cut = -.25
    values = {"native_stock": [0. if i == 0 and role == "factual" else 1., 1.],
              "all_layer_cut": [all_cut] * 2, "all_layer_rotated_removal": [.75] * 2}
    for b, (first, last) in enumerate(r.BANDS):
        cut_gain = (.375 + i / 32 + s / 32, .375 + i / 32 + s / 32,
                    (-.125, .75, .75)[s], .75)[b]
        retention_gain = (.375 + i / 64, .375 + i / 64, .5, .75)[b]
        retain = .5 if b < 3 else all_cut - .125
        if role == "sham":
            cut_gain += 4.
        prefix = f"{first}-{last}"
        values.update({f"{prefix}.cut_band": [-.125] * 2, f"{prefix}.rotated_band_cut": [cut_gain - .125] * 2,
                       f"{prefix}.retain_band": [retain] * 2,
                       f"{prefix}.rotated_band_add_back": [retain - retention_gain] * 2})
    return values


def build_records(labels, seed_index):
    workers, legacy = [], []
    layer_audits = {arm: [active_audit(r.action_for(arm, layer)) for layer in r.LAYERS] for arm in r.ARMS}
    for i, label in enumerate(labels):
        base = {"id": label["id"], "width": 640, "senders": 127, "receivers": 20}
        work, prior = dict(base, worlds=[]), dict(base, family=label["family"], worlds={})
        for record in label["worlds"]:
            role, expected = record["role"], record["expected"]
            raw = {arm: [signed * (2 * bit - 1) for signed, bit in zip(gold, expected, strict=True)]
                   for arm, gold in gold_values(i, seed_index, role).items()}
            work["worlds"].append({"margins": raw, "audit": layer_audits})
            prior["worlds"][role] = {"expected": expected, "margins": {old: raw[new] for new, old in r.LEGACY_ARMS.items()}}
        workers.append(work)
        legacy.append(prior)
    return workers, legacy


def make_release(root):
    stage, layout, legacy = (root / name for name in ("stage", "layout", "legacy"))
    for directory in (stage, layout, legacy):
        directory.mkdir(mode=0o700)
    labels = [owner_label(i) for i in range(PAIRS)]
    key = write(layout / "short.key.private.json", {"study": r.LAYOUT_STUDY, "rows": labels})
    wire = write(layout / "short.wire.private.json", b"invented wire fixture")
    ancestry = {field: pin(field) for field in ("source_receipt_sha256", "source_wire_sha256", "source_key_sha256")}
    parent = write(layout / "layout.safe.json", {"held_groups": PAIRS, **ancestry})
    tokenizer = pin("generated tokenizer")
    manifest = write(layout / "short.safe.json", {"study": r.LAYOUT_STUDY, "held_groups": PAIRS,
                     "key_sha256": key, "wire_sha256": wire, "parent_layout_sha256": parent,
                     "tokenizer_sha256": tokenizer, **ancestry})
    gate = write(layout / "short_competence.safe.json", {"protocol": "kam-wikisql-compact-flash-v1",
                 "short_oracle_replay_authorized": True, "layout_manifest_sha256": manifest,
                 "seeds": r.SEEDS, "held_pairs": PAIRS})
    boundary_path = root / "boundary.safe.json"
    boundary = write(boundary_path, {"protocol": "kam-wikisql-preoption-boundary-v1", "layout_manifest_sha256": manifest,
                     "tokenizer_sha256": tokenizer, "paired_components": PAIRS, "mirrored_option_prefix_exact": True,
                     "cuda_model_scoring_performed": False, "causal_prefix_length_range": [620, 620],
                     "tokens_after_boundary_range": [20, 20]})
    source = dict(zip(r.SOURCE_FIELDS, (manifest, key, gate, boundary), strict=True))
    jobs = []
    references, legacy_pins = {}, {}
    for s, seed in enumerate(r.SEEDS):
        worker_rows, archived_rows = build_records(labels, s)
        native = write(layout / f"short_competence-{seed}.private.json", {"invented": seed})
        refs = {"flash_reference_sha256": native, "adapter_sha256": pin(f"generated-adapter-{seed}")}
        refs.update(source)
        legacy_sha = write(legacy / r.tape_names(seed)[1], {"study": r.LEGACY_STUDY, "seed": seed,
                           "stock_margins_exact": True, "same_value_replay_exact": True, "paired_components": PAIRS,
                           "records": archived_rows, **refs})
        references[str(seed)] = {"flash_reference_sha256": native, "adapter_sha256": refs["adapter_sha256"]}
        legacy_pins[str(seed)] = legacy_sha
        jobs.append((worker_rows, refs, legacy_sha))
    dev_path, held_path, protocol_path = (root / name for name in ("dev.safe.json", "held.safe.json", "protocol.md"))
    dev = write(dev_path, {"study": r.LEGACY_STUDY, "paired_components": PAIRS, "seeds": r.SEEDS,
                           "audit": {"native_stock_margins_exact_all_cases": True}, **source,
                           "references_sha256_by_seed": references, "private_tape_sha256_by_seed": legacy_pins,
                           "contrasts": {"flash_removal_loss_beyond_sham": {"factual_and_changed": {"passes_held_site_gate": True}}}})
    held = write(held_path, {"study": "kam-wikisql-held-flash-edge-owner-grade-v1", "decision": "held_primary_pass",
                           "development_receipt_sha256": dev, "treatment_interpreted": True, "paired_components": PAIRS,
                           "fixed_seeds": r.SEEDS, "stock_competence": {"passed": True},
                           "primary_check": {"passed": True}, "fidelity": {"passed": True},
                           "contrasts": {"evidence_removal_loss_beyond_rotated_sham": {"factual_and_changed":
                                         {"mean": 1.0, "paired_95_interval": [.6, 1.4], "mean_by_seed": [1., 1., 1.]}}}})
    protocol = write(protocol_path, b"invented prospect source pin")
    for s, (seed, job) in enumerate(zip(r.SEEDS, jobs, strict=True)):
        rows, refs, archived = job
        readout = {"study": r.WORKER_STUDY, "phase": "full", "seed": seed, "job_id": str(10+s), "paired_components": PAIRS,
                   "worlds_per_case": 3, "mirrors_per_world": 2, "layers": r.LAYERS, "band_arms": r.ARMS,
                   "source_checkpoint_sha256": pin(f"generated-source-{seed}"), "same_value_replay_components": 1,
                   "held_worlds_accessed": False, "records": rows, **dict.fromkeys(r.CHECK_FLAGS, True),
                   "parent_layout_sha256": parent, "layout_wire_sha256": wire, "tokenizer_sha256": tokenizer,
                   "protocol_sha256": protocol, "development_receipt_sha256": dev, "public_held_gate_sha256": held,
                   "legacy_edge_reference_sha256": archived, **refs}
        write(stage / r.tape_names(seed)[0], readout)
    tape_manifest = stage / "tapes.sha256"
    args = Namespace(stage=stage, layout_stage=layout, legacy_stage=legacy, tape_manifest=tape_manifest,
                     boundary_receipt=boundary_path, protocol=protocol_path, development_receipt=dev_path,
                     public_held_gate=held_path, output=root / "result.safe.json")
    update_manifest(args)
    return args, {"PROTOCOL_PIN": protocol, "DEVELOPMENT_PIN": dev, "HELD_PIN": held}


def update_manifest(args):
    lines = "".join(f"{r.file_pin(args.stage / r.tape_names(seed)[0])}  {r.tape_names(seed)[0]}\n" for seed in r.SEEDS)
    args.tape_manifest_sha256 = write(args.tape_manifest, lines.encode())


def should_reject(args, wanted):
    try:
        r.summarize(args)
    except ValueError as error:
        assert wanted in str(error), str(error)
    else:
        raise AssertionError("reducer accepted inconsistent generated evidence")


def verify_decisions(out):
    index = np.arange(PAIRS, dtype=float)
    cut = .375 + index / 32 + (0 + 1 + 2) / (32 * 3)
    retention = .375 + index / 64
    assert math.isclose(out["bands"]["1-8"]["cut"]["factual_changed"]["mean"], float(cut.mean()))
    assert math.isclose(out["controls"]["all_layer_loss_beyond_rotation"]["factual_changed"]["mean"], 1.)
    assert out["bootstrap"]["primary_count"] == 8 and out["bootstrap"]["draws"] == 20_000
    # The last two cut/retain pairs are constant by family. Only the copied
    # first two pairs contribute to the maximum-centered interval width.
    rng = np.random.default_rng(738161)
    roster = rng.integers(PAIRS, size=(20_000, PAIRS))
    possible = np.maximum(abs(cut[roster].mean(axis=1) - cut.mean()),
                          abs(retention[roster].mean(axis=1) - retention.mean()))
    assert math.isclose(out["bootstrap"]["simultaneous_half_width"], float(np.quantile(possible, .95)))
    for band in out["bands"].values():
        for name in ("cut", "retention"):
            result = band[name]["factual_changed"]
            assert math.isclose(result["simultaneous_95_interval"][1] - result["mean"],
                                out["bootstrap"]["simultaneous_half_width"])
    rejected = dict((arm, np.zeros((3, PAIRS, 3, 2))) for arm in r.ARMS)
    rejected["all_layer_rotated_removal"].fill(1.5)
    controls, _, _, eligible, nominee = r.decide(rejected, roster)
    assert not eligible and nominee is None
    assert controls["all_layer_loss_beyond_rotation"]["factual_changed"]["mean"] == 1.5


def main():
    with TemporaryDirectory(prefix=".generated-band-reducer-") as tmp, patch.object(r, "CASES", PAIRS):
        args, pins = make_release(Path(tmp))
        tape = args.stage / r.tape_names(r.SEEDS[0])[0]
        original = tape.read_bytes()
        with patch.multiple(r, **pins):
            out = r.summarize(args)
            assert out["eligible_bands"] == ["1-8", "9-16"] and out["nominee"] == "1-8"
            assert out["scores"]["native_stock"]["strict_both_worlds_both_orders"]["correct"] == 9
            assert out["scores"]["native_stock"]["worlds"]["sham"]["both_orders"]["correct"] == 12
            assert out["bands"]["17-24"]["gate"]["cut"]["all_three_fixed_fits_positive"] is False
            assert out["bands"]["25-32"]["gate"]["positive_retention_minus_all_cut"] is False
            assert out["bands"]["1-8"]["cut"]["worlds"]["sham"]["mean"] > 4.
            verify_decisions(out)
            assert out["dose"]["cross_arm"]["all_layer_removal"]["within_one_percent"] == 3 * PAIRS * 3 * 32
            assert out["dose"]["by_arm"]["1-8.rotated_band_add_back"]["rotations"]["active_mirror_writes"] == 3 * PAIRS * 3 * 8 * 2
            assert owner_label(0)["id"] not in json.dumps(out, allow_nan=False)
            with patch.object(r, "pinned_json", wraps=r.pinned_json) as handler:
                write(tape, original + b" ")
                should_reject(args, "blinded tape")
                assert all(call.args[0].name != "short.key.private.json" for call in handler.call_args_list)
            changed = json.loads(original)
            m = changed["records"][0]["worlds"][0]["margins"]["native_stock"]
            assert m[0] == 0.
            m[0] = -m[0]
            write(tape, changed)
            update_manifest(args)
            should_reject(args, "archived native margin word")
            changed = json.loads(original)
            changed["records"][0]["worlds"][0]["audit"]["1-8.rotated_band_add_back"][0]["reference"] = "F"
            write(tape, changed)
            update_manifest(args)
            should_reject(args, "registered reference")
            changed = json.loads(original)
            changed["records"][0]["worlds"][0]["audit"]["1-8.rotated_band_cut"][0]["geometry"]["changed_coordinates"][0] = 0
            write(tape, changed)
            update_manifest(args)
            should_reject(args, "changed coordinates")
            write(tape, original)
            update_manifest(args)
            assert r.summarize(args) == out
    print("Generated owner custody, exact global parity, paired eight-contrast selection and dose audit passed.")


if __name__ == "__main__":
    main()
