"""Owner-side grading for the frozen WikiSQL development Flash layer-band decision."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import stat
import struct
from tempfile import TemporaryDirectory

import numpy as np


STUDY = "kam-wikisql-development-flash-layer-band-owner-grade-v1"
WORKER_STUDY = "kam-wikisql-development-flash-layer-bands-v1"
LEGACY_STUDY = "kam-wikisql-evidence-edge-bundle-v1"
LAYOUT_STUDY = "kam-wikisql-native-value-path-short-v1"
PROTOCOL_PIN = "5accc10c5cac2a918f6169ef43642a1996438e9aca4d14b0cfc5d59e76f5f1f4"
DEVELOPMENT_PIN = "c00bb2b9d1bacd0f92c36ccb5b7719b394b16b95ecd27af444beb491863c07e8"
HELD_PIN = "8eb47a50537617d0a3b8cdb4a0f82548f62c4206d2d2068d118ed43aa28bb549"
SEEDS = (731201, 731211, 731221)
CASES = 48
WORLDS = ("factual", "changed", "sham")
LAYERS = tuple(range(32))
BANDS = ((1, 8), (9, 16), (17, 24), (25, 32))
BAND_ARMS = {"cut_band": ("cut", "native"), "rotated_band_cut": ("rotate_removal", "native"),
             "retain_band": ("native", "cut"), "rotated_band_add_back": ("rotate_add_back", "cut")}
GLOBAL_ACTIONS = {"native_stock": "native", "all_layer_cut": "cut", "all_layer_rotated_removal": "rotate_removal"}
LEGACY_ARMS = {"native_stock": "flash", "all_layer_cut": "flash_removal", "all_layer_rotated_removal": "flash_sham"}
ARMS = tuple(GLOBAL_ACTIONS) + tuple(f"{first}-{last}.{arm}" for first, last in BANDS for arm in BAND_ARMS)
SOURCE_FIELDS = ("layout_manifest_sha256", "layout_key_sha256", "gate_sha256", "boundary_sha256")
CHECK_FLAGS = ("stock_logits_exact", "stock_margins_exact", "archived_global_margins_exact",
               "same_value_replay_exact", "all_head_flash_only")
DOSE_FIELDS = ("raw_l2", "issued_l2", "raw_radial_cosine", "issued_radial_cosine", "cosine_to_target_delta",
               "changed_receiver_rows", "changed_heads", "changed_coordinates",
               "local_dose_match", "result_norm_match", "real_geometry_feasible")
DRAWS, DRAW_SEED, TARGET = 20_000, 738161, .20
HEADS, HEAD_WIDTH, BLOCK = 32, 128, 64
HASH = re.compile(r"[0-9a-f]{64}")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def is_hash(value):
    return isinstance(value, str) and bool(HASH.fullmatch(value))


def check_owner_path(path, *, directory=False, private=True):
    info = path.stat(follow_symlinks=False)
    kind = stat.S_ISDIR if directory else stat.S_ISREG
    require(kind(info.st_mode), "expected a regular file or a real owner directory")
    if private:
        require(info.st_uid == os.geteuid() and not info.st_mode & 0o077, "expected owner-only data permissions")


def file_pin(path, *, private=False):
    check_owner_path(path, private=private)
    with path.open("rb") as stream:
        digest = sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def pinned_json(path, pin, *, private=False):
    check_owner_path(path, private=private)
    raw = path.read_bytes()
    require(is_hash(pin) and sha256(raw).hexdigest() == pin, "an authenticated JSON input changed")
    return json.loads(raw)


def tape_names(seed):
    return f"layer-band-{seed}.private.json", f"edge-bundle-{seed}.private.json"


def tape_manifest(path, pin):
    check_owner_path(path)
    content = path.read_bytes()
    require(is_hash(pin) and sha256(content).hexdigest() == pin, "the sealed tape roster changed")
    entries = {}
    for line in content.decode("ascii").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64}) [ *](layer-band-[0-9]+\.private\.json)", line)
        require(bool(match) and match[2] not in entries, "the sealed tape roster is malformed or repeated")
        entries[match[2]] = match[1]
    require(set(entries) == {tape_names(seed)[0] for seed in SEEDS} and len(set(entries.values())) == len(SEEDS),
            "the sealed tape roster lacks three distinct fixed-fit files")
    return entries


def public_authority(args):
    require(file_pin(args.protocol) == PROTOCOL_PIN, "the registered layer-band protocol changed")
    development = pinned_json(args.development_receipt, DEVELOPMENT_PIN)
    held = pinned_json(args.public_held_gate, HELD_PIN)
    primary = held["contrasts"]["evidence_removal_loss_beyond_rotated_sham"]["factual_and_changed"]
    require(development["study"] == LEGACY_STUDY and tuple(development["seeds"]) == SEEDS
            and development["paired_components"] == CASES
            and development["audit"]["native_stock_margins_exact_all_cases"] is True
            and development["contrasts"]["flash_removal_loss_beyond_sham"]["factual_and_changed"]["passes_held_site_gate"] is True,
            "the frozen development all-layer comparator was not admitted")
    require(held["study"] == "kam-wikisql-held-flash-edge-owner-grade-v1"
            and held["development_receipt_sha256"] == DEVELOPMENT_PIN
            and tuple(held["fixed_seeds"]) == SEEDS and held["paired_components"] == CASES
            and held["decision"] == "held_primary_pass" and held["treatment_interpreted"] is True
            and held["stock_competence"]["passed"] is True
            and all(held["fidelity"].values()) and all(held["primary_check"].values())
            and primary["mean"] >= TARGET and primary["paired_95_interval"][0] > 0
            and len(primary["mean_by_seed"]) == len(SEEDS) and min(primary["mean_by_seed"]) > 0,
            "the public held all-layer prerequisite was not satisfied")
    return development


def admit_intake(args, development, entries):
    for path in (args.stage, args.layout_stage, args.legacy_stage, args.output.parent):
        check_owner_path(path, directory=True)
    short = args.layout_stage
    layout = pinned_json(short / "short.safe.json", development["layout_manifest_sha256"])
    parent = pinned_json(short / "layout.safe.json", layout["parent_layout_sha256"])
    gate = pinned_json(short / "short_competence.safe.json", development["gate_sha256"])
    boundary = pinned_json(args.boundary_receipt, development["boundary_sha256"])
    require(layout["study"] == LAYOUT_STUDY and layout["held_groups"] == parent["held_groups"] == CASES
            and layout["key_sha256"] == development["layout_key_sha256"]
            and all(is_hash(layout[field]) and layout[field] == parent[field]
                    for field in ("source_receipt_sha256", "source_wire_sha256", "source_key_sha256")),
            "the compact source manifest does not bind its exact parent, wire and key")
    require(gate["protocol"] == "kam-wikisql-compact-flash-v1" and gate["short_oracle_replay_authorized"] is True
            and gate["layout_manifest_sha256"] == development["layout_manifest_sha256"]
            and tuple(gate["seeds"]) == SEEDS and gate["held_pairs"] == CASES,
            "the frozen development Flash competence gate is missing or incompatible")
    require(boundary["protocol"] == "kam-wikisql-preoption-boundary-v1"
            and boundary["layout_manifest_sha256"] == development["layout_manifest_sha256"]
            and boundary["tokenizer_sha256"] == layout["tokenizer_sha256"] and boundary["paired_components"] == CASES
            and boundary["mirrored_option_prefix_exact"] is True and boundary["cuda_model_scoring_performed"] is False,
            "the frozen CPU receiver-boundary authorization is missing or incompatible")
    require(file_pin(short / "short.wire.private.json", private=True) == layout["wire_sha256"],
            "the owner input wire differs from its committed development layout")
    for seed in SEEDS:
        name, legacy = tape_names(seed)
        references = development["references_sha256_by_seed"][str(seed)]
        require(file_pin(args.stage / name, private=True) == entries[name]
                and file_pin(args.legacy_stage / legacy, private=True) == development["private_tape_sha256_by_seed"][str(seed)]
                and file_pin(short / f"short_competence-{seed}.private.json", private=True) == references["flash_reference_sha256"],
                "a blinded tape or its archived control failed owner-side authentication")
    # The earlier branches only hash files that can contain per-case outcomes.
    # Open the owner orientation key only after every blinded tape is authenticated.
    key = pinned_json(short / "short.key.private.json", layout["key_sha256"], private=True)
    require(key["study"] == LAYOUT_STUDY and len(key["rows"]) == CASES,
            "the owner orientation key lacks the exact development roster")
    identity = {field: development[field] for field in SOURCE_FIELDS}
    identity.update({"parent_layout_sha256": layout["parent_layout_sha256"], "layout_wire_sha256": layout["wire_sha256"],
                     "tokenizer_sha256": layout["tokenizer_sha256"], "protocol_sha256": PROTOCOL_PIN,
                     "development_receipt_sha256": DEVELOPMENT_PIN, "public_held_gate_sha256": HELD_PIN})
    return key["rows"], identity, boundary


def action_for(arm, layer):
    if arm in GLOBAL_ACTIONS:
        return GLOBAL_ACTIONS[arm]
    interval, kind = arm.split(".")
    first, last = map(int, interval.split("-"))
    return BAND_ARMS[kind][0 if first <= layer + 1 <= last else 1]


def source_record(label):
    require(is_hash(label["id"]) and is_hash(label["family"]), "an owner source identity is malformed")
    worlds = label["worlds"]
    require(len(worlds) == len(WORLDS) and {item["role"] for item in worlds} == set(WORLDS),
            "the owner key lost a factual, changed or same-answer world")
    expected = {item["role"]: item["expected"] for item in worlds}
    require(all(type(pair) is list and len(pair) == 2 and all(type(v) is int for v in pair)
                and pair in ([0, 1], [1, 0]) for pair in expected.values())
            and expected["factual"] == expected["sham"] == expected["changed"][::-1],
            "answer order does not invert within each mirror and only on the factual edit")
    geometry = label["geometries"]["aligned_short"]
    width, question = geometry["width"], geometry["question_start"]
    require(type(width) is int and type(question) is int and 0 < question < width
            and geometry["query_rows"] == [width - 1] and geometry["native_eligible"] is True,
            "source row is outside the frozen native geometry")
    blocks, foil = geometry["evidence_blocks"], geometry["foil_blocks"]
    require(bool(blocks) and bool(foil) and not set(blocks) & set(foil) and len(set(foil)) == len(foil)
            and all(type(value) is int and 0 <= value for value in (*blocks, *foil)),
            "invalid sealed evidence block roster")
    positions = lambda ids: {i for block in set(ids) for i in range(max(1, block * BLOCK), min(question, (block + 1) * BLOCK))}
    source, background = positions(blocks), positions(foil)
    start, end = geometry["gold_span"]
    require(0 < start < end <= question and set(range(start, end)).issubset(source)
            and 0 < len(source) <= len(background), "the sealed evidence blocks do not cover the factual edit")
    return width, question, len(source), [item["role"] for item in worlds], expected


def finite_pair(pair, *, missing=False):
    require(type(pair) is list and len(pair) == 2
            and all((missing and x is None) or (type(x) in (int, float) and math.isfinite(x)) for x in pair),
            "expected finite numeric values in both exact option orders")
    return pair


def flags(pair):
    require(type(pair) is list and len(pair) == 2 and all(type(x) is bool for x in pair),
            "both mirror audit flags must be booleans")
    return pair


def signed_words(pair):
    return tuple(struct.pack("!d", float(value)) for value in finite_pair(pair))


def bounded_counts(pair, limit):
    require(type(pair) is list and len(pair) == 2 and all(type(x) is int and 0 <= x <= limit for x in pair),
            "changed-count audit exceeded its registered row/head/coordinate extent")
    return pair


def verify_dose(item, action, receivers):
    require(item["action"] == action, "an archived layer action does not follow the frozen band schedule")
    if action == "native":
        require(set(item) == {"action"}, "a native layer must not claim a receiver intervention")
        return None
    orientation = ("F0", "F") if action == "rotate_add_back" else ("F", "F0")
    require((item["reference"], item["target"]) == orientation and item["unregistered_receiver_words_exact"] is True,
            "receiver operation does not preserve its registered reference or untouched rows")
    data = item["geometry"]
    raw, issued = (finite_pair(data[name]) for name in ("raw_l2", "issued_l2"))
    rms_scale = math.sqrt(receivers * HEADS * HEAD_WIDTH)
    require(data["selected_rows"] == receivers and all(x >= 0 for x in (*raw, *issued))
            and all(math.isclose(a / rms_scale, b, rel_tol=1e-11)
                    for name, values in (("raw_rms", raw), ("issued_rms", issued))
                    for a, b in zip(values, finite_pair(data[name]), strict=True)),
            "the native dose is inconsistent with its registered receiver extent")
    counts = data["changed_heads_by_receiver"]
    require(type(counts) is list and len(counts) == 2
            and all(type(row) is list and len(row) == receivers
                    and all(type(x) is int and 0 <= x <= HEADS for x in row) for row in counts),
            "invalid auditable changed-head extent")
    changed_rows = bounded_counts(data["changed_receiver_rows"], receivers)
    changed_coordinates = bounded_counts(data["changed_coordinates"], receivers * HEADS * HEAD_WIDTH)
    heads = [sum(row) for row in counts]
    require(changed_rows == [sum(x > 0 for x in row) for row in counts]
            and all(h <= n <= h * HEAD_WIDTH and (n > 0) == (norm > 0)
                    for h, n, norm in zip(heads, changed_coordinates, issued, strict=True)),
            "changed coordinates do not agree with the recorded represented dose")
    local = flags(data["within_one_percent_raw_norm"])
    require(local == [abs(a - b) <= .01 * a for a, b in zip(raw, issued, strict=True)],
            "local BF16 displacement-match flags disagree with recorded norms")
    if action == "cut":
        require(raw == issued, "a direct-cut dose differs from its native zero-sender write")
        matched, feasible = [np.nan, np.nan], [np.nan, np.nan]
    else:
        target, realized = (finite_pair(data[name]) for name in ("donor_result_norm", "sham_result_norm"))
        matched = flags(data["within_one_percent_result_norm"])
        feasible = flags(data["result_norm_compatible_in_real_geometry"])
        require(all(x >= 0 for x in (*target, *realized))
                and matched == [abs(a - b) <= .01 * a for a, b in zip(target, realized, strict=True)],
                "result-norm match flags disagree with recorded BF16 result norms")
    angles = [finite_pair(data[name], missing=True)
              for name in ("raw_radial_cosine", "issued_radial_cosine", "cosine_to_target_delta")]
    require(all(value is None or -1 <= value <= 1 for pair in angles for value in pair),
            "reported cosine is outside the valid interval")
    return (raw, issued, *angles, changed_rows, heads, changed_coordinates, local, matched, feasible)


def collect_fit(tape, legacy, labels, identity, development, seed, margins, doses, index):
    fit = development["references_sha256_by_seed"][str(seed)]
    bindings = dict(identity, flash_reference_sha256=fit["flash_reference_sha256"], adapter_sha256=fit["adapter_sha256"],
                    legacy_edge_reference_sha256=development["private_tape_sha256_by_seed"][str(seed)])
    require(tape["study"] == WORKER_STUDY and tape["phase"] == "full" and tape["seed"] == seed
            and str(tape["job_id"]).isdecimal() and tape["paired_components"] == CASES
            and tape["worlds_per_case"] == 3 and tape["mirrors_per_world"] == 2
            and tuple(tape["layers"]) == LAYERS and tuple(tape["band_arms"]) == ARMS
            and all(tape.get(key) == value for key, value in bindings.items())
            and is_hash(tape["source_checkpoint_sha256"]) and tape["same_value_replay_components"] == 1
            and all(tape.get(field) is True for field in CHECK_FLAGS) and tape["held_worlds_accessed"] is False,
            "band worker tape does not bind the full registered development replay and fidelity checks")
    require(legacy["study"] == LEGACY_STUDY and legacy["seed"] == seed and legacy["paired_components"] == CASES
            and legacy["flash_reference_sha256"] == fit["flash_reference_sha256"]
            and legacy["adapter_sha256"] == fit["adapter_sha256"]
            and all(legacy[field] == identity[field] for field in SOURCE_FIELDS)
            and legacy["stock_margins_exact"] is True and legacy["same_value_replay_exact"] is True
            and len(tape["records"]) == len(legacy["records"]) == len(labels) == CASES,
            "the three exact archived development-arm controls are missing")
    coordinates = []
    for case_index, (row, old, label) in enumerate(zip(tape["records"], legacy["records"], labels, strict=True)):
        width, question, senders, roles, expected = source_record(label)
        receivers = row["receivers"]
        require(set(row) == {"id", "width", "senders", "receivers", "worlds"} and row["id"] == old["id"] == label["id"]
                and old["family"] == label["family"] and row["width"] == old["width"] == width
                and row["senders"] == old["senders"] == senders and type(receivers) is int
                and 0 < receivers < width - question and receivers == old["receivers"]
                and len(row["worlds"]) == 3 and set(old["worlds"]) == set(WORLDS),
                "case alignment or pre-option geometry differs from the frozen development key")
        coordinates.append((width, senders, receivers))
        for role, world in zip(roles, row["worlds"], strict=True):
            require(set(world) == {"margins", "audit"} and set(world["margins"]) == set(world["audit"]) == set(ARMS)
                    and old["worlds"][role]["expected"] == expected[role],
                    "a worker tape leaks orientation or lost registered arms/world order")
            old_margins = old["worlds"][role]["margins"]
            where = (index, case_index, WORLDS.index(role))
            sign = 2 * np.asarray(expected[role]) - 1
            for arm in ARMS:
                pair = world["margins"][arm]
                words = signed_words(pair)
                if arm in LEGACY_ARMS:
                    require(words == signed_words(old_margins[LEGACY_ARMS[arm]]),
                            "a global band arm changed an archived native margin word")
                margins[arm][where] = sign * pair
                history = world["audit"][arm]
                require(type(history) is list and len(history) == len(LAYERS),
                        "the worker tape lost exact-once all-layer audit coverage")
                for layer, item in enumerate(history):
                    measured = verify_dose(item, action_for(arm, layer), receivers)
                    if measured is not None:
                        doses[arm][(*where, layer)] = np.asarray(measured, dtype=np.float64).T
    return coordinates


def estimate(per_fit, draws):
    cases = per_fit.mean(axis=0)
    mean = float(cases.mean())
    sampled = cases[draws].mean(axis=1)
    return {"mean": mean, "mean_by_seed": per_fit.mean(axis=1).tolist(),
            "paired_95_interval": np.quantile(sampled, (.025, .975)).tolist()}, sampled - mean


def strict_accuracy(passes):
    return {"correct": int(passes.sum()), "denominator": int(passes.size),
            "correct_by_seed": passes.sum(axis=1).tolist(), "denominator_per_seed": passes.shape[1]}


def score(data, draws):
    both = (data > 0).all(axis=3)
    return {"mean_margin_factual_changed": estimate(data[:, :, :2].mean(axis=(2, 3)), draws)[0],
            "strict_both_worlds_both_orders": strict_accuracy(both[:, :, :2].all(axis=2)),
            "strict_all_six_views": strict_accuracy(both.all(axis=2)),
            "worlds": {role: {"margin": estimate(data[:, :, i].mean(axis=2), draws)[0],
                              "both_orders": strict_accuracy(both[:, :, i]),
                              "orders": [{"accuracy": strict_accuracy(data[:, :, i, j] > 0),
                                          "margin": estimate(data[:, :, i, j], draws)[0],
                                          "ties_by_seed": (data[:, :, i, j] == 0).sum(axis=1).tolist()}
                                         for j in range(2)]}
                       for i, role in enumerate(WORLDS)}}


def contrast(data, left, right, draws):
    diff = data[left] - data[right]
    main, centered = estimate(diff[:, :, :2].mean(axis=(2, 3)), draws)
    strict = lambda arm: (data[arm][:, :, :2] > 0).all(axis=(2, 3)).astype(np.float64)
    return {"factual_changed": main,
            "strict_both_worlds_both_orders_change": estimate(strict(left) - strict(right), draws)[0],
            "worlds": {role: estimate(diff[:, :, i].mean(axis=2), draws)[0] for i, role in enumerate(WORLDS)}}, centered


def decide(margins, draws):
    controls = {}
    for name, a, b in (("all_layer_loss_beyond_rotation", "all_layer_rotated_removal", "all_layer_cut"),
                       ("all_layer_loss_from_stock", "native_stock", "all_layer_cut")):
        controls[name] = contrast(margins, a, b, draws)[0]
    bands, centered = {}, []
    for first, last in BANDS:
        band = f"{first}-{last}"
        arm = lambda kind: f"{band}.{kind}"
        contrasts = {}
        for name, a, b in (("cut", arm("rotated_band_cut"), arm("cut_band")),
                           ("retention", arm("retain_band"), arm("rotated_band_add_back")),
                           ("retention_minus_all_cut", arm("retain_band"), "all_layer_cut"),
                           ("stock_minus_retention", "native_stock", arm("retain_band"))):
            contrasts[name], fluctuations = contrast(margins, a, b, draws)
            if name in ("cut", "retention"):
                centered.append(fluctuations)
        bands[band] = contrasts
    half_width = float(np.quantile(np.max(np.abs(centered), axis=0), .95))
    eligible = []
    for band, result in bands.items():
        gate = {}
        target_effects = []
        for direction in ("cut", "retention"):
            primary = result[direction]["factual_changed"]
            mean = primary["mean"]
            primary["simultaneous_95_interval"] = [mean - half_width, mean + half_width]
            gate[direction] = {"point_at_least_0p20": mean >= TARGET,
                               "simultaneous_lower_positive": mean - half_width > 0,
                               "all_three_fixed_fits_positive": min(primary["mean_by_seed"]) > 0}
            target_effects.append(mean)
        gate["positive_retention_minus_all_cut"] = result["retention_minus_all_cut"]["factual_changed"]["mean"] > 0
        gate["passes"] = (all(gate["cut"].values()) and all(gate["retention"].values())
                          and gate["positive_retention_minus_all_cut"])
        result["gate"] = gate
        result["selection_score_minimum_primary_mean"] = min(target_effects)
        if gate["passes"]:
            eligible.append(band)
    # Bands are inserted in frozen layer order. max returns the earlier exact tie.
    nominee = max(eligible, key=lambda band: bands[band]["selection_score_minimum_primary_mean"], default=None)
    return controls, bands, half_width, eligible, nominee


def numeric_summary(values):
    observed = values[np.isfinite(values)]
    return {"n": int(observed.size), "undefined": int(values.size - observed.size),
            "median": float(np.median(observed)) if observed.size else None,
            "p05_p95": np.quantile(observed, (.05, .95)).tolist() if observed.size else None}


def summarize_dose(values):
    table = dict(zip(DOSE_FIELDS, values.T, strict=True))
    flags_out = {name: {"passing": int(np.nansum(table.pop(name))), "available": int(np.isfinite(values[:, i]).sum())}
                 for i, name in enumerate(DOSE_FIELDS) if name in DOSE_FIELDS[-3:]}
    return {"active_mirror_writes": len(values), "match_counts": flags_out,
            "dose": {name: numeric_summary(value) for name, value in table.items()}}


def dose_summary(doses):
    by_arm = {}
    for arm, data in doses.items():
        active = np.isfinite(data[..., 0])
        rotations = np.broadcast_to([action_for(arm, layer).startswith("rotate") for layer in LAYERS],
                                    (*active.shape[:-2], len(LAYERS)))[..., None]
        by_arm[arm] = {"all_active": summarize_dose(data[active]), "rotations": summarize_dose(data[active & rotations]),
                       "by_layer": {str(layer + 1): summarize_dose(data[:, :, :, layer][active[:, :, :, layer]])
                                    for layer in LAYERS if action_for(arm, layer) != "native"}}
    pairs = {"all_layer_removal": ("all_layer_rotated_removal", "all_layer_cut", "rotate_removal")}
    for start, end in BANDS:
        band = f"{start}-{end}"
        pairs[f"{band}.removal"] = (f"{band}.rotated_band_cut", f"{band}.cut_band", "rotate_removal")
        pairs[f"{band}.retention_shared_complement"] = (f"{band}.rotated_band_add_back", f"{band}.retain_band", "cut")
    cross = {}
    for name, (a, b, action) in pairs.items():
        layers = [layer for layer in LAYERS if action_for(a, layer) == action]
        left, right = (doses[arm][:, :, :, layers, :, 1] for arm in (a, b))
        require(np.isfinite(left).all() and np.isfinite(right).all(), "paired issue doses lack a required active layer")
        ratio = np.divide(left, right, out=np.full(left.shape, np.nan), where=right > 0)
        cross[name] = {"first_arm": a, "denominator_arm": b, "layers": [layer + 1 for layer in layers],
                       "within_one_percent": int((np.abs(left - right) <= .01 * right).sum()),
                       "mirror_writes": int(left.size), "ratio": numeric_summary(ratio)}
    return {"by_arm": by_arm, "cross_arm": cross,
            "retained_native_band_local_counterfactual_observed": False,
            "dose_failures_exclude_source_cases": False}


def summarize(args):
    development = public_authority(args)
    entries = tape_manifest(args.tape_manifest, args.tape_manifest_sha256)
    labels, identity, boundary = admit_intake(args, development, entries)
    require(len({row["id"] for row in labels}) == len({row["family"] for row in labels}) == CASES,
            "the owner development roster contains repeat source families")
    shape = (len(SEEDS), CASES, len(WORLDS))
    margins = {arm: np.empty((*shape, 2)) for arm in ARMS}
    doses = {arm: np.full((*shape, len(LAYERS), 2, len(DOSE_FIELDS)), np.nan) for arm in ARMS}
    jobs, checkpoint_pins, geometry = [], {}, None
    for index, seed in enumerate(SEEDS):
        name, old_name = tape_names(seed)
        tape = pinned_json(args.stage / name, entries[name], private=True)
        old_pin = development["private_tape_sha256_by_seed"][str(seed)]
        legacy = pinned_json(args.legacy_stage / old_name, old_pin, private=True)
        coordinates = collect_fit(tape, legacy, labels, identity, development, seed, margins, doses, index)
        require(geometry is None or geometry == coordinates, "one fit changed the registered source geometry")
        geometry = coordinates
        jobs.append(str(tape["job_id"]))
        checkpoint_pins[str(seed)] = tape["source_checkpoint_sha256"]
        del tape, legacy
    require(len(set(jobs)) == len(SEEDS), "the blinded tapes must come from three fixed-fit terminal jobs")
    prefixes = [width - receivers for width, _, receivers in geometry]
    sender_counts = [senders for _, senders, _ in geometry]
    receiver_counts = [receivers for _, _, receivers in geometry]
    require([min(prefixes), max(prefixes)] == boundary["causal_prefix_length_range"]
            and [min(receiver_counts), max(receiver_counts)] == boundary["tokens_after_boundary_range"],
            "checked receiver geometry did not reproduce the committed causal boundary")
    draws = np.random.default_rng(DRAW_SEED).integers(CASES, size=(DRAWS, CASES))
    controls, bands, half, eligible, nominee = decide(margins, draws)
    return {"study": STUDY, **identity, "sources_paired": CASES, "fixed_seeds": SEEDS, "jobs": jobs,
            "reducer_sha256": file_pin(Path(__file__)), "worlds": WORLDS, "mirrors_per_world": 2,
            "worker_tape_sha256_manifest": args.tape_manifest_sha256,
            "worker_tape_sha256_by_seed": {str(seed): entries[tape_names(seed)[0]] for seed in SEEDS},
            "worker_source_checkpoint_sha256_by_seed": checkpoint_pins,
            "geometry": {"source_token_count_range": [min(sender_counts), max(sender_counts)],
                         "receiver_token_count_range": [min(receiver_counts), max(receiver_counts)]},
            "bootstrap": {"seed": DRAW_SEED, "draws": DRAWS, "unit": "paired whole question, fixed fits",
                          "primary_count": len(BANDS) * 2, "simultaneous_half_width": half,
                          "primary_contrasts": [f"{band}.{name}" for band in bands for name in ("cut", "retention")],
                          "method": "95th percentile of maximum absolute centered deviation"},
            "audit": {"all_blind_tapes_authenticated_before_orientation": True, "native_global_margin_words_exact": True,
                      "all_layer_schedules_and_receiver_writes_checked": True, "held_worlds_used_in_selection": False},
            "scores": {arm: score(data, draws) for arm, data in margins.items()},
            "controls": controls, "bands": bands, "dose": dose_summary(doses),
            "eligible_bands": eligible, "nominee": nominee,
            "decision": "one_band_nominated" if nominee is not None else "no_band_passed"}


def main():
    os.umask(0o077)
    location = Path(__file__).resolve().parent
    parser = ArgumentParser(description=__doc__)
    for argument in ("stage", "layout-stage", "legacy-stage", "boundary-receipt", "tape-manifest", "output"):
        parser.add_argument(f"--{argument}", required=True, type=Path)
    parser.add_argument("--tape-manifest-sha256", required=True)
    parser.add_argument("--protocol", type=Path, default=location / "LAYER_BAND_LOCALIZATION.md")
    parser.add_argument("--development-receipt", type=Path, default=location / "edge-bundle.safe.json")
    parser.add_argument("--public-held-gate", type=Path, default=location.parents[1] /
                        "wikisql_held_edge_source/held-flash-edge.safe.json")
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        raise ValueError("the aggregate requires a fresh output file")
    result = summarize(args)
    payload = json.dumps(result, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    with TemporaryDirectory(prefix=".pending-band-grade-", dir=args.output.parent) as temporary:
        buffered = Path(temporary) / args.output.name
        buffered.write_text(payload, encoding="utf-8")
        os.link(buffered, args.output)


if __name__ == "__main__":
    main()
