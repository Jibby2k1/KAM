"""Generated owner release, reference parity and four-contrast nomination checks."""

from argparse import Namespace
from hashlib import sha256
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import reduce_halves as r
from fixture_reduce_layer_band import active_audit, owner_label


N = 4


def pin(label):
    return sha256(label.encode()).hexdigest()


def sealed_bytes(value):
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def write(path, value):
    raw = value if isinstance(value, bytes) else sealed_bytes(value)
    path.write_bytes(raw)
    path.chmod(0o600)
    return sha256(raw).hexdigest()


def panels():
    shape = (len(r.SEEDS), N, len(r.WORLDS), 2)
    dose = np.arange(N)[None, :, None, None] / 16
    table = {r.STOCK: np.ones(shape), r.ALL_CUT: np.full(shape, -.25), r.ALL_ROTATION: np.full(shape, .75),
             f"{r.PARENT}.cut_band": np.full(shape, -.25), f"{r.PARENT}.rotated_band_cut": np.full(shape, .75),
             f"{r.PARENT}.retain_band": np.full(shape, .75), f"{r.PARENT}.rotated_band_add_back": np.full(shape, .25)}
    table[r.STOCK][0, 0, 0, 0] = 0.
    for half in r.HALVES:
        table.update({f"{half}.cut_band": np.full(shape, -.25),
                      f"{half}.rotated_band_cut": np.full(shape, .25) + dose,
                      f"{half}.retain_band": np.full(shape, .50),
                      f"{half}.rotated_band_add_back": np.full(shape, .125) - 2 * dose})
    return table


def setup_layout(args):
    labels = [owner_label(i) for i in range(N)]
    owner_key = write(args.layout_stage / "short.key.private.json", {"study": r.band.LAYOUT_STUDY, "rows": labels})
    wire = write(args.layout_stage / "short.wire.private.json", b"generated opaque wire that owner does not decode")
    ancestry = {field: pin(field) for field in ("source_receipt_sha256", "source_wire_sha256", "source_key_sha256")}
    parent = write(args.layout_stage / "layout.safe.json", {"held_groups": N, **ancestry})
    tokenizer = pin("fictional pinned tokenizer")
    layout = write(args.layout_stage / "short.safe.json", {"study": r.band.LAYOUT_STUDY, "held_groups": N,
                   "wire_sha256": wire, "key_sha256": owner_key, "parent_layout_sha256": parent,
                   "tokenizer_sha256": tokenizer, **ancestry})
    gate = write(args.layout_stage / "short_competence.safe.json", {"protocol": "kam-wikisql-compact-flash-v1",
                 "short_oracle_replay_authorized": True, "layout_manifest_sha256": layout,
                 "seeds": r.SEEDS, "held_pairs": N})
    boundary = write(args.boundary_receipt, {"protocol": "kam-wikisql-preoption-boundary-v1", "layout_manifest_sha256": layout,
                     "tokenizer_sha256": tokenizer, "paired_components": N, "mirrored_option_prefix_exact": True,
                     "cuda_model_scoring_performed": False, "causal_prefix_length_range": [620, 620],
                     "tokens_after_boundary_range": [20, 20]})
    source = dict(zip(r.SOURCE_FIELDS, (layout, owner_key, wire, parent, gate, boundary, tokenizer), strict=True))
    return labels, source


def records(labels, array, fit, historical):
    arm_audits = {arm: [active_audit(r.band.action_for(arm, layer)) for layer in r.LAYERS]
                  for arm in r.ARMS}
    out = []
    for i, label in enumerate(labels):
        worlds = []
        for world in label["worlds"]:
            role, labels_for_order = world["role"], world["expected"]
            index = r.WORLDS.index(role)
            margins = {arm: [float(a) * (2 * y - 1) for a, y in zip(array[arm][fit, i, index], labels_for_order, strict=True)]
                       for arm in (r.REFERENCES if historical else r.ARMS)}
            if historical:
                for name in r.band.ARMS:
                    margins.setdefault(name, [7., 9.])
            worlds.append({"margins": margins, "audit": {} if historical else arm_audits})
        out.append({"id": label["id"], "width": 640, "senders": 127, "receivers": 20, "worlds": worlds})
    return out


def update_manifest(args):
    manifest = "".join(f"{r.band.file_pin(args.stage / name)}  {name}\n"
                       for seed in r.SEEDS for name in (r.tape_name(seed),))
    args.tape_manifest_sha256 = write(args.tape_manifest, manifest.encode())


def make_release(root):
    args = Namespace(stage=root / "new", archived_band_stage=root / "archived", layout_stage=root / "owner",
                     boundary_receipt=root / "boundary.safe.json", development_receipt=root / "nomination.safe.json",
                     held_band_receipt=root / "confirmation.safe.json", protocol=r.HERE / "PROTOCOL.md",
                     tape_manifest=root / "halves.sha256", edge_development_receipt=root / "edge.safe.json")
    for directory in (args.stage, args.archived_band_stage, args.layout_stage):
        directory.mkdir(mode=0o700)
    labels, source = setup_layout(args)
    references = {str(seed): {"adapter_sha256": pin(f"adapter-{seed}"), "flash_reference_sha256": pin(f"flash-{seed}")}
                  for seed in r.SEEDS}
    edge_pins = {str(seed): pin(f"edge-tape-{seed}") for seed in r.SEEDS}
    edge = {"study": r.band.LEGACY_STUDY, "seeds": r.SEEDS, "private_tape_sha256_by_seed": edge_pins,
            "references_sha256_by_seed": references, **{name: source[name] for name in r.band.SOURCE_FIELDS}}
    edge_pin = write(args.edge_development_receipt, edge)
    endpoint_pins = {str(seed): pin(f"source-checkpoint-{seed}") for seed in r.SEEDS}
    arrays = panels()
    shared = {}
    old_pins = {}
    for fit, seed in enumerate(r.SEEDS):
        base = {**source, "seed": seed, "phase": "full", "paired_components": N, "worlds_per_case": 3, "mirrors_per_world": 2,
                "layers": r.LAYERS, "development_receipt_sha256": edge_pin, "adapter_sha256": references[str(seed)]["adapter_sha256"],
                "source_checkpoint_sha256": endpoint_pins[str(seed)], "public_held_gate_sha256": r.band.HELD_PIN,
                "flash_reference_sha256": references[str(seed)]["flash_reference_sha256"],
                "legacy_edge_reference_sha256": edge_pins[str(seed)], "same_value_replay_components": 1,
                "held_worlds_accessed": False}
        shared[seed] = base
        old_pins[str(seed)] = write(args.archived_band_stage / r.old_tape_name(seed),
                                   {**base, "study": r.band.WORKER_STUDY, "protocol_sha256": r.band.PROTOCOL_PIN,
                                    "band_arms": r.band.ARMS, "job_id": str(10 + fit), **dict.fromkeys(r.OLD_CHECKS, True),
                                    "records": records(labels, arrays, fit, True)})
    dev = {**source, "study": r.band.STUDY, "nominee": r.PARENT, "eligible_bands": [r.PARENT],
           "decision": "one_band_nominated", "bands": {r.PARENT: {"gate": {"passes": True}}},
           "sources_paired": N, "fixed_seeds": r.SEEDS, "protocol_sha256": r.band.PROTOCOL_PIN,
           "public_held_gate_sha256": r.band.HELD_PIN, "development_receipt_sha256": edge_pin,
           "worker_source_checkpoint_sha256_by_seed": endpoint_pins, "worker_tape_sha256_by_seed": old_pins,
           "audit": {"held_worlds_used_in_selection": False}}
    dev_pin = write(args.development_receipt, dev)
    held = {"study": "kam-wikisql-held-band-confirmation-owner-grade-v1", "decision": "held_band_pass", "nominee": r.PARENT,
            "paired_families": N, "fixed_seeds": r.SEEDS, "development_nomination_sha256": dev_pin,
            "prospect_sha256": r.band.PROTOCOL_PIN, "prior_held_receipt_sha256": r.band.HELD_PIN,
            "stock_gate": {"passed": True}, "all_layer": {"gate": {"passed": True}},
            "band": {"positive_recovery_over_all_cut": True, "primary": {
                name: {"gate": {"passed": True}} for name in ("rotated_cut_minus_cut", "retain_minus_rotated_add_back")}}}
    held_pin = write(args.held_band_receipt, held)
    for fit, seed in enumerate(r.SEEDS):
        write(args.stage / r.tape_name(seed),
              {**shared[seed], "study": r.WORKER_STUDY, "protocol_sha256": r.PROTOCOL_PIN,
               "development_nomination_sha256": dev_pin, "held_confirmation_sha256": held_pin,
               "parent_band_tape_sha256": old_pins[str(seed)], "band_arms": r.ARMS, "job_id": str(40 + fit),
               **dict.fromkeys(r.NEW_CHECKS, True), "records": records(labels, arrays, fit, False)})
    update_manifest(args)
    return args, labels, edge_pin, dev_pin, held_pin


def reject(fn, reason):
    try:
        fn()
    except ValueError as error:
        assert reason in str(error), str(error)
    else:
        raise AssertionError("owner grader accepted invalid generated control")


def check_selection(result):
    assert result["decision"] == "one_half_nominated"
    assert result["eligible_halves"] == ["9-12", "13-16"] and result["nominee"] == "9-12"
    assert result["scores"][r.STOCK]["strict_both_worlds_both_orders"]["correct"] == 11
    halves = result["halves"]
    assert halves["9-12"]["retain_minus_parent_retain"]["factual_changed"]["mean"] == -.25
    assert halves["9-12"]["retain_minus_all_cut"]["factual_changed"]["mean"] == .75
    assert result["references"]["parent_rotated_cut_minus_cut"]["factual_changed"]["mean"] == 1.
    draw = np.random.Generator(np.random.PCG64(738211)).integers(N, size=(20_000, N))
    cut, retain = .5 + np.arange(N) / 16, .375 + np.arange(N) / 8
    exact = np.quantile(np.maximum(abs(cut[draw].mean(axis=1) - cut.mean()), abs(retain[draw].mean(axis=1) - retain.mean())), .95)
    assert math.isclose(result["bootstrap"]["simultaneous_95_half_width"], float(exact))
    values = panels()
    values["9-12.rotated_band_cut"][0].fill(-.375)
    _, reports, _, passers, nominee = r.compare(values, draw)
    assert not reports["9-12"]["gate"]["rotated_cut_minus_cut"]["positive_in_every_fixed_fit"]
    assert passers == ["13-16"] and nominee == "13-16"
    values = panels()
    for half in r.HALVES:
        values[f"{half}.retain_band"].fill(-.5)
        values[f"{half}.rotated_band_add_back"].fill(-1.)
    references, reports, _, passers, nominee = r.compare(values, draw)
    assert nominee is None and passers == []
    assert all(not report["gate"]["retain_minus_all_cut_positive"] for report in reports.values())
    assert references["parent_rotated_cut_minus_cut"]["factual_changed"]["mean"] == 1.


def test_ownership(root):
    args, labels, edge_pin, dev_pin, held_pin = make_release(root)
    with patch.multiple(r, CASES=N, NOMINATION_PIN=dev_pin, HELD_CONFIRMATION_PIN=held_pin), patch.object(r.band, "DEVELOPMENT_PIN", edge_pin):
        result = r.reduce(args)
        check_selection(result)
        assert r.reduce(args) == result
        assert all(row["id"] not in sealed_bytes(result).decode() and row["family"] not in sealed_bytes(result).decode() for row in labels)

        file = args.stage / r.tape_name(r.SEEDS[0])
        second = args.archived_band_stage / r.old_tape_name(r.SEEDS[0])
        for attempted in (file, second):
            original = attempted.read_bytes()
            write(attempted, original + b" ")
            with patch.object(r.band, "pinned_json", wraps=r.band.pinned_json) as read:
                reject(lambda: r.reduce(args), "before opening orientation")
                assert all(call.args[0].name != "short.key.private.json" for call in read.call_args_list)
            write(attempted, original)

        original = file.read_bytes()
        changed = json.loads(original)
        exact_worlds = changed["records"][0]["worlds"]
        margins = exact_worlds[0]["margins"][r.STOCK]
        assert margins[0] == 0.
        margins[0] = -margins[0]
        write(file, changed)
        update_manifest(args)
        reject(lambda: r.reduce(args), "do not match the archived fit")
        changed = json.loads(original)
        changed["records"][1]["worlds"][0]["margins"]["9-16.retain_band"][1] += .125
        write(file, changed)
        update_manifest(args)
        reject(lambda: r.reduce(args), "do not match the archived fit")
        changed = json.loads(original)
        changed["records"][0]["worlds"][0]["audit"]["9-12.cut_band"][7] = active_audit("cut")
        write(file, changed)
        update_manifest(args)
        reject(lambda: r.reduce(args), "frozen band schedule")
        write(file, original)
        update_manifest(args)
        assert r.reduce(args) == result


def main():
    with TemporaryDirectory(prefix="generated-half-band-owner-") as directory:
        test_ownership(Path(directory))
    print("Generated half-band owner custody, exact seven-reference parity, gates and simultaneous intervals passed.")


if __name__ == "__main__":
    main()
