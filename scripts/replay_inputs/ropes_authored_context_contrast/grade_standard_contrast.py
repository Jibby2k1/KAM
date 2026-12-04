"""Authenticate all frozen ROPES readers, then grade complete author contrasts."""

from argparse import ArgumentParser
from hashlib import sha1, sha256
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import stat
from tempfile import TemporaryDirectory
from types import ModuleType

import numpy as np


STUDY = "kam-ropes-author-contrast-standard-v1"
PROTOCOL_PIN = "d504dd2898d18707935b3196c992be3e772604f6b538aa9f2a38f4f5392f225e"
BATCH_AMENDMENT_PIN = "db14702d937b600e7702c9bfd6e151494e90393a1d5371bfc7f3851ac708f83e"
FROZEN_SOURCE_PIN = "287db3a19fec1cd381a2292eacce027ccd327971b0ceb51f60a2748e90287baf"
SOURCE_CENSUS_PIN = "2c51b5f9d4320c7f8b3d0776b7f3c3166f88fed6d1fdd888a89e19ef82397a4b"
E314_ARCHIVE = "4fdc6244658b2bf46eeccf437492925badbe3de0ed2196cd10d3205f0dffcd48"
E314_MANIFEST = "e9d28d2465e7b536d996164bc5908e48a8ce7fcb60c09f9ff1bb2cffb75fd2fe"
E314_LOCK = "75e4c36780d119092a83e98c29305a235e42487aa764f99d68f54c99599c28a5"
AUTHOR_PIN = "defc2b6fd711bf00e8757d38f516ab553d930322565bb6449e8ea9ffb9465a97"
AUTHOR_MEMBERS = {
    "original": "a4d4cc6fec141925c858b5274e2d5d35ae43970c130f1ce008da1bec16b8ddad",
    "edit": "6c814fe87869b0d36f8b5d2d674ceefe89fa369fc483d6ba769975e235e431ca",
}
SEEDS = (731201, 731211, 731221)
PAIRS, COMPONENTS = 974, 97
HISTORICAL_PAIRS, REMAINDER_COMPONENTS = 820, 21
DRAWS, BOOTSTRAP_SEED = 8192, 314197
PROJECTION_CAP, APPLICATION_CAP = 1200, 1420
EDIT_PATTERNS = ("none", "background", "situation", "question", "background+situation", "background+question",
                 "situation+question", "background+situation+question")
MODEL_METRICS = ("original_em", "original_word_f1", "edited_em", "edited_word_f1", "author_consistency")
EFFECT_METRICS = (*MODEL_METRICS, "edited_minus_original_em_gain")
PARITY_FIELDS = ("generated_b8_repeat_parity", "generated_b4_repeat_parity", "generated_b8_singleton_parity",
                 "generated_b4_singleton_parity", "generated_b8_b4_parity")
AMENDED_PARITY_FIELDS = (
    "generated_b8_repeat_parity", "generated_b8_singleton_parity", "generated_tail_b8_duplicate_parity",
    "generated_tail_b8_reference_parity", "generated_tail_b8_singleton_parity", "generated_tail_b8_repeat_parity",
)
AMENDED_PHYSICAL_GEOMETRY = {"physical_batch_size": 8, "physical_batches": 244}
HEX = re.compile(r"[0-9a-f]{64}\Z")
JOB_ID = re.compile(r"[1-9][0-9]*\Z")
BINDING = {"study": STUDY, "protocol_sha256": PROTOCOL_PIN, "e314_lock_sha256": E314_LOCK}


def require(condition, error):
    if not condition:
        raise ValueError(error)


def owner_directory(path):
    info = path.lstat()
    require(stat.S_ISDIR(info.st_mode) and info.st_uid == os.geteuid() and not info.st_mode & 0o077,
            "an owner role directory is missing or shared")


def digest(value):
    return type(value) is str and HEX.fullmatch(value) is not None


def read_bytes(path, *, private=False):
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as handle:
        info = os.fstat(handle.fileno())
        require(stat.S_ISREG(info.st_mode), "an input is not a regular custody file")
        if private:
            require(info.st_uid == os.geteuid() and not info.st_mode & 0o077, "a private role input is shared")
        return handle.read()


def signed_bytes(path, pin, *, private=False):
    raw = read_bytes(path, private=private)
    require(digest(pin) and sha256(raw).hexdigest() == pin, "a required sealed input failed SHA-256 authentication")
    return raw


def unique_object(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "a sealed JSON object repeats a field")
    return result


def invalid_constant(_):
    raise ValueError("a sealed JSON object contains nonfinite data")


def decode(raw):
    return json.loads(raw, object_pairs_hook=unique_object, parse_constant=invalid_constant)


def match(row, expected):
    return all(type(row.get(key)) is type(value) and row[key] == value for key, value in expected.items())


def load_e314(stage):
    import sys

    stage = stage.resolve()
    manifest = signed_bytes(stage / "E314_STAGE.sha256", E314_MANIFEST)
    assets = {}
    for line in manifest.decode("ascii").splitlines():
        pin, name = line.split("  ", 1)
        path = PurePosixPath(name)
        require(not path.is_absolute() and ".." not in path.parts and name not in assets,
                "invalid frozen E314 stage reference")
        assets[name] = signed_bytes(stage / path, pin)
    require(sha256(assets["LOCK_E314.json"]).hexdigest() == E314_LOCK, "the prior model/scorer lock changed")
    config = decode(assets["LOCK_E314.json"])
    require(all(sha256(assets[name]).hexdigest() == pin for name, pin in config["source_pins"].items())
            and tuple(config["model"]["seeds"]) == SEEDS and config["model"]["recipe"] == "lower_lr_kl05"
            and config["max_new_tokens"] == 64 and config["batch"] == 8
            and config["author_grader"]["sha256"] == AUTHOR_PIN,
            "the inherited reader, checkpoints or grader commitments changed")

    # Execute only the exact archived source bytes, rather than reopening code after its hash check.
    modules = {}
    names = ("common_e314", "materialize_e314", "grade_e314")
    require(not any(name in sys.modules for name in names), "unverified archived grader imports are already loaded")
    try:
        for name in names:
            filename = stage / (name + ".py")
            module = ModuleType(name)
            module.__file__ = str(filename)
            sys.modules[name] = modules[name] = module
            exec(compile(assets[filename.name], str(filename), "exec"), module.__dict__)
    finally:
        for name in modules:
            sys.modules.pop(name, None)
    common = modules["common_e314"]
    models = tuple(common.model_key(triple) for triple in common.assignments(config))
    checkpoint_manifest = decode(assets["engine/checkpoints.json"])
    selection = decode(assets["engine/selection.json"])
    expected = config["model"]
    require((selection["model"], selection["selected_recipe"], selection["selected_kl_weight"], selection["seeds"])
            == (expected["id"], expected["recipe"], expected["kl"], expected["seeds"])
            and checkpoint_manifest["selection_sha256"] == sha256(assets["engine/selection.json"]).hexdigest()
            and set(checkpoint_manifest["models"]) == set(models), "registered E314 adapter roster changed")
    adapters = {key: checkpoint_manifest["models"][key]["adapter_sha256"] for key in models}
    require(all(digest(pin) if not key.startswith("0-") else pin is None for key, pin in adapters.items()),
            "adapter commitments do not match the frozen matched and untouched readers")
    return config, models, adapters, modules["grade_e314"]


def pinned_author(path, config):
    expected = config["author_grader"]
    raw = signed_bytes(path, AUTHOR_PIN)
    require(len(raw) == expected["exact_bytes"]
            and sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() == expected["blob_sha1"],
            "author evaluator bytes or publisher Git blob differ")
    evaluator = ModuleType("pinned_ropes_author_evaluator")
    exec(compile(raw, str(path), "exec"), evaluator.__dict__)
    return evaluator


def source_receipt(path, pin, config):
    row = decode(signed_bytes(path, pin))
    expected = BINDING | {"source_census_sha256": SOURCE_CENSUS_PIN, "pairs": PAIRS,
                          "paired_components": COMPONENTS, "author_members_sha256": AUTHOR_MEMBERS}
    require(set(row) == set(expected) | {"blind_wire_sha256", "gold_sha256", "geometry"}
            and match(row, expected) and all(digest(row[key]) for key in ("blind_wire_sha256", "gold_sha256")),
            "source receipt no longer binds the two exact author objects and complete census")
    shape = row["geometry"]
    dimensions = {"rows": 1948, "batches": 244, "full_batches": 243, "tail_batch_size": 4}
    min_width, max_width = (shape[name] for name in ("min_native_prompt_tokens", "max_native_prompt_tokens"))
    require(set(shape) == set(dimensions) | {"min_native_prompt_tokens", "max_native_prompt_tokens",
                                            "physical_batch_width_histogram"} and match(shape, dimensions)
            and type(min_width) is type(max_width) is int
            and 0 < min_width <= max_width <= config["context"] - config["max_new_tokens"],
            "source receipt changed the complete contrast batching scope")
    histogram = shape["physical_batch_width_histogram"]
    require(type(histogram) is list and all(type(entry) is list and len(entry) == 3
            and all(type(value) is int for value in entry) for entry in histogram), "invalid source width histogram")
    full = [entry for entry in histogram if entry[0] == 8]
    require(histogram == [[4, max_width, 1], *full]
            and full == sorted(full) and len({entry[1] for entry in full}) == len(full)
            and all(min_width <= width <= max_width and count > 0 for _, width, count in full)
            and sum(entry[2] for entry in full) == 243, "source receipt lost its sorted B8 and B4 physical shapes")
    return row


def scheduler_jobs(supplied, models):
    result = {}
    for record in supplied:
        key, separator, job = record.partition("=")
        require(separator and key in models and key not in result and JOB_ID.fullmatch(job),
                "each external scheduler job binding must be a unique MODEL_KEY=SLURM_JOB_ID")
        result[key] = job
    require(set(result) == set(models) and len(set(result.values())) == len(models),
            "the external scheduler roster must bind seven distinct completed model tasks")
    return result


def commitments(path, pin, jobs, source_pin, amendment):
    record = decode(signed_bytes(path, pin))
    expected = {"study": STUDY, "protocol_sha256": PROTOCOL_PIN, "source_receipt_sha256": source_pin} | amendment
    require(set(record) == set(expected) | {"models"} and match(record, expected)
            and set(record["models"]) == set(jobs), "external digest manifest scope or model roster differs")
    for key, item in record["models"].items():
        names = {"terminal_sha256", "predictions_sha256", "timing_admission_sha256"}
        require(set(item) == names | {"job_id"} and item["job_id"] == jobs[key]
                and all(digest(item[name]) for name in names),
                "external receipt commitments or scheduler identity differ")
    return record["models"]


def positive(value, cap=math.inf):
    return type(value) in (float, int) and math.isfinite(value) and 0 < value <= cap


def memory_valid(memory, config):
    return type(memory) is dict and set(memory) == {"peak_allocated_bytes", "peak_reserved_bytes"} and all(
        type(value) is int and positive(value, config["runtime"]["max_cuda_bytes"]) for value in memory.values()
    ) and memory["peak_allocated_bytes"] <= memory["peak_reserved_bytes"]


def eos_valid(eos):
    return (type(eos) is list and bool(eos) and all(type(token) is int and 0 <= token for token in eos)
            and len(eos) == len(set(eos)))


def verify_timing(doc, binding, source, config):
    amended = "batch_amendment_sha256" in binding
    parity = AMENDED_PARITY_FIELDS if amended else PARITY_FIELDS
    physical = AMENDED_PHYSICAL_GEOMETRY if amended else {}
    fields = {"actual_cache_parity", "native_wire_opened_before_admission", "native_geometry",
              "forced_physical_width", "warmed_forced_64_batch_s", "load_wall_s", "projection_s", "memory", "go",
              "effective_eos_ids", *parity}
    expected = binding | physical
    require(set(doc) == set(expected) | fields and match(doc, expected)
            and all(doc[key] is True for key in parity)
            and doc["go"] is True and doc["native_wire_opened_before_admission"] is False
            and doc["native_geometry"] == source["geometry"] and type(doc["forced_physical_width"]) is int
            and doc["forced_physical_width"] == source["geometry"]["max_native_prompt_tokens"]
            and memory_valid(doc["memory"], config) and eos_valid(doc["effective_eos_ids"])
            and positive(doc["load_wall_s"]) and positive(doc["projection_s"], PROJECTION_CAP),
            "timing admission has invalid geometry, parity, memory or application authority")
    cache = doc["actual_cache_parity"]
    require(set(cache) == {"mean_abs", "max_abs", "same_argmax", "cases"}
            and type(cache["cases"]) is type(cache["same_argmax"]) is int and cache["same_argmax"] == cache["cases"] == 2
            and all(type(cache[name]) in (int, float) and math.isfinite(cache[name]) for name in ("mean_abs", "max_abs"))
            and 0 <= cache["mean_abs"] < .2 and cache["mean_abs"] <= cache["max_abs"], "actual cached reader probe differs")
    times = doc["warmed_forced_64_batch_s"]
    runs = {"b8": physical["physical_batches"] + 2} if amended else {"b8": 244, "b4": 2}
    require(set(times) == set(runs) and all(type(lane) is list and len(lane) == 2 and all(map(positive, lane))
            for lane in times.values()), "the worst-width timing probes differ from the registered physical batches")
    runtime = config["runtime"]
    elapsed_floor = doc["load_wall_s"] + runtime["projection_slack"] * math.fsum(
        count * max(times[size]) for size, count in runs.items()
    ) + runtime["closeout_seconds"]
    require(doc["projection_s"] + 1e-9 >= elapsed_floor, "timing projection omitted a native batch, repeat or closeout")


def prediction_rows(rows, count, budget):
    require(type(rows) is list and len(rows) == count, "prediction file lost its full interleaved native denominator")
    for ordinal, row in enumerate(rows):
        require(set(row) == {"ordinal", "completion", "stop", "generated_tokens"}
                and type(row["ordinal"]) is int and row["ordinal"] == ordinal and type(row["completion"]) is str
                and type(row["generated_tokens"]) is int and (
                    (row["stop"] == "eos" and 0 <= row["generated_tokens"] < budget)
                    or (row["stop"] == "budget" and row["generated_tokens"] == budget)),
                "prediction ordinals, completion type or EOS/cap semantics changed")
    return rows


def checked_outputs(work, entries, source, source_pin, config, adapters, amendment):
    owner_directory(work)
    files = {"terminal_sha256": "terminal.json", "predictions_sha256": "predictions.json",
             "timing_admission_sha256": "timing-admission.json"}
    sealed = {}
    # Close and authenticate every fit's three artifacts before parsing any
    # completions or opening the owner gold role.
    for key, refs in entries.items():
        folder = work / key
        owner_directory(folder)
        sealed[key] = {name: signed_bytes(folder / filename, refs[name], private=True)
                       for name, filename in files.items()}
    output = {}
    expected_eos = None
    for key, data in sealed.items():
        terminal, prediction, timing = (decode(data[name]) for name in files)
        pin = entries[key]["timing_admission_sha256"]
        binding = BINDING | {"source_receipt_sha256": source_pin, "model_key": key} | amendment
        terminal_expected = binding | {"status": "complete", "rows": source["geometry"]["rows"],
                                       "gold_accessed": False, "output_sha256": entries[key]["predictions_sha256"],
                                       "timing_admission_sha256": pin}
        require(set(terminal) == set(terminal_expected) and match(terminal, terminal_expected),
                "a terminal receipt did not exactly close its reader and output")
        verify_timing(timing, binding, source, config)
        eos = timing["effective_eos_ids"]
        if expected_eos is None:
            expected_eos = eos
        require(eos == expected_eos, "the frozen EOS alphabet changed between readers")
        predicted = binding | {"blind_wire_sha256": source["blind_wire_sha256"], "adapter_sha256": adapters[key],
                               "timing_admission_sha256": pin, "gpu": config["runtime"]["gpu"],
                               "first_native_batch_repeated_exactly": True, "tail_native_batch_repeated_exactly": True,
                               "eos_ids": timing["effective_eos_ids"]}
        if amendment:
            predicted["tail_native_duplicates_exact"] = True
        require(set(prediction) == set(predicted) | {"rows", "native_batch_seconds", "application_s", "memory"}
                and match(prediction, predicted) and positive(prediction["application_s"], APPLICATION_CAP)
                and memory_valid(prediction["memory"], config), "prediction identity, native repeats or runtime differs")
        clocks = prediction["native_batch_seconds"]
        require(type(clocks) is list and len(clocks) == source["geometry"]["batches"] and all(map(positive, clocks))
                and math.fsum(clocks) <= prediction["application_s"] + 1e-9,
                "native decode clocks do not fit the reader application scope")
        output[key] = prediction_rows(prediction["rows"], source["geometry"]["rows"], config["max_new_tokens"])
    return output


def gold_rows(document, *, pairs=PAIRS, components=COMPONENTS, historical=HISTORICAL_PAIRS,
              remainder_components=REMAINDER_COMPONENTS):
    expected = {"study": STUDY, "protocol_sha256": PROTOCOL_PIN}
    require(set(document) == set(expected) | {"rows"} and match(document, expected),
            "owner orientation and answer sidecar belongs to another study")
    rows = document["rows"]
    require(type(rows) is list and len(rows) == pairs, "owner packet lost part of the authored denominator")
    identities = set()
    reservation_by_component = {}
    fields = {"ordinal", "id", "component", "history_reserved", "edit_pattern", "original_answers", "edited_answers"}
    for ordinal, row in enumerate(rows):
        require(set(row) == fields and type(row["ordinal"]) is int and row["ordinal"] == ordinal
                and type(row["id"]) is str and bool(row["id"]) and row["id"] not in identities
                and type(row["component"]) is int and type(row["history_reserved"]) is bool
                and row["edit_pattern"] in EDIT_PATTERNS
                and all(type(row[name]) is list and row[name] and all(type(answer) is str for answer in row[name])
                        for name in ("original_answers", "edited_answers")),
                "owner IDs, interleaved alignment, field grouping or either answer list differs")
        identities.add(row["id"])
        previous = reservation_by_component.setdefault(row["component"], row["history_reserved"])
        require(previous is row["history_reserved"], "a historical reservation split a complete source component")
    require(set(reservation_by_component) == set(range(components))
            and sum(row["history_reserved"] for row in rows) == historical
            and sum(not reserved for reserved in reservation_by_component.values()) == remainder_components,
            "source components or the reserved/remainder denominators changed")
    return rows


def dataset(rows):
    return [{"paragraphs": [{"qas": [
        {"id": row["id"], "answers": [{"text": answer} for answer in row["answers"]]} for row in rows
    ]}]}]


def score_model(old, author, predictions, gold):
    count = len(gold)
    require(len(predictions) == 2 * count and len({row["id"] for row in gold}) == count,
            "two complete prediction dictionaries and common unique pair IDs are required")
    side_rows = tuple([{"id": row["id"], "answers": row[name]} for row in gold]
                      for name in ("original_answers", "edited_answers"))
    strings = tuple([row["completion"] for row in predictions[offset::2]] for offset in (0, 1))
    dictionaries = tuple({row["id"]: value for row, value in zip(side, outputs, strict=True)}
                         for side, outputs in zip(side_rows, strings, strict=True))
    require(all(len(output) == len(side) == count and tuple(output) == tuple(row["id"] for row in side)
                for side, output in zip(side_rows, dictionaries, strict=True)),
            "original and edited scorer dictionaries did not preserve author positional pairing")
    ordinary = tuple(old.score_all(author, outputs, side) for side, outputs in zip(side_rows, strings, strict=True))
    joint = ordinary[0][:, 0] * ordinary[1][:, 0]
    official = author.evaluate_contrast(dataset(side_rows[0]), dictionaries[0],
                                        dataset(side_rows[1]), dictionaries[1])
    expected = dict(zip(("original_exact_match", "original_f1", "contrast_exact_match", "contrast_f1", "consistency"),
                        (*ordinary[0].mean(axis=0), *ordinary[1].mean(axis=0), joint.mean()), strict=True))
    require(set(official) == set(expected) and all(math.isclose(official[key], value, rel_tol=0, abs_tol=1e-12)
                                                   for key, value in expected.items()),
            "publisher contrast evaluator disagrees with the independent side or paired consistency metric")
    flags = np.asarray([[not old.normalized(item["completion"]), item["stop"] == "budget"]
                        for item in predictions], dtype=bool).reshape(count, 2, 2)
    return np.column_stack((*ordinary, joint)), flags


def scores(array, flags, mask):
    means = 100 * array[mask].mean(axis=0)
    counts = flags[mask].sum(axis=0).tolist()
    return {"pairs": int(mask.sum()), **dict(zip((metric + "_percent" for metric in MODEL_METRICS),
                                                  means.tolist(), strict=True)),
            "normalized_blank_counts": dict(zip(("original", "edited"), (counts[0][0], counts[1][0]), strict=True)),
            "cap_hit_counts": dict(zip(("original", "edited"), (counts[0][1], counts[1][1]), strict=True))}


def draw_multiplicities(rng, draws, count):
    samples = rng.integers(count, size=(draws, count))
    weights = np.zeros(samples.shape, dtype=np.int64)
    np.add.at(weights, (np.arange(draws)[:, None], samples), 1)
    return weights


def crossed_bootstrap(differences, components, seeds=SEEDS, *, draws=DRAWS, random_seed=BOOTSTRAP_SEED):
    fit_count, count, width = differences.shape
    component_count = int(components.max()) + 1
    sizes = np.bincount(components, minlength=component_count)
    require(len(seeds) == fit_count and width == len(EFFECT_METRICS) and len(components) == count
            and sizes.min() > 0 and sizes.sum() == count, "unpaired or empty source components reached the bootstrap")
    rng = np.random.Generator(np.random.PCG64(random_seed))
    seed_weights = draw_multiplicities(rng, draws, fit_count) / fit_count
    source_weights = draw_multiplicities(rng, draws, component_count)
    blocks = np.stack([differences[:, components == c].sum(axis=1) for c in range(component_count)])
    numerator = (source_weights @ blocks.reshape(component_count, fit_count * width)).reshape(-1, fit_count, width)
    denominator = (source_weights @ sizes)
    by_fit = numerator * (100. / denominator[:, None, None])
    crossed = np.einsum("ds,dsm->dm", seed_weights, by_fit)
    crossed_bounds = np.quantile(crossed, (.025, .975), axis=0)
    component_bounds = np.quantile(by_fit.mean(axis=1), (.025, .975), axis=0)
    fit_bounds = np.quantile(by_fit, (.025, .975), axis=0)
    pooled = differences.mean(axis=(0, 1)) * 100
    fit_points = differences.mean(axis=1) * 100
    bounds = {}
    for idx, metric in enumerate(EFFECT_METRICS):
        bounds[metric] = {"kam_minus_dot_pp": float(pooled[idx]),
                          "crossed_paired_seed_and_component_95_pp": crossed_bounds[:, idx].tolist(),
                          "fixed_fit_component_only_95_pp": component_bounds[:, idx].tolist(),
                          "per_seed_pp": dict(zip(map(str, seeds), fit_points[:, idx].tolist(), strict=True)),
                          "per_seed_component_only_95_pp": {str(seed): fit_bounds[:, s, idx].tolist()
                                                            for s, seed in enumerate(seeds)}}
    return bounds


def descriptive(differences, mask, components, *, removed_component_ranges=False):
    values = 100 * differences[:, mask].mean(axis=1)
    result = {metric: {"point_pp": float(values[:, j].mean()),
                       "per_seed_pp": dict(zip(map(str, SEEDS), values[:, j].tolist(), strict=True))}
              for j, metric in enumerate(EFFECT_METRICS)}
    selected = np.unique(components[mask])
    if removed_component_ranges:
        require(len(selected) >= 2, "leave-one-component sensitivity requires at least two components")
        omitted = np.stack([100 * differences[:, mask & (components != component)].mean(axis=(0, 1))
                            for component in selected])
        for j, metric in enumerate(EFFECT_METRICS):
            result[metric]["leave_one_component_out_min_max_pp"] = [
                float(omitted[:, j].min()), float(omitted[:, j].max()),
            ]
    return {"pairs": int(mask.sum()), "components": int(len(selected)), "matched_differences": result}


def gates(contrasts):
    current, robustness = contrasts["edited_em"], contrasts["edited_minus_original_em_gain"]
    checks = {"edited_gain_at_least_5_points": current["kam_minus_dot_pp"] >= 5.,
              "edited_gain_positive_in_all_three_fits": all(value > 0. for value in current["per_seed_pp"].values()),
              "edited_gain_positive_crossed_lower_95": current["crossed_paired_seed_and_component_95_pp"][0] > 0.,
              "robustness_crossed_lower_95_above_minus_5": robustness["crossed_paired_seed_and_component_95_pp"][0] > -5.}
    checks["edited_advantage_reproduces"] = all(checks[key] for key in (
        "edited_gain_at_least_5_points", "edited_gain_positive_in_all_three_fits", "edited_gain_positive_crossed_lower_95"
    ))
    checks["robustness_claim_authorized"] = checks["edited_advantage_reproduces"] and checks[
        "robustness_crossed_lower_95_above_minus_5"
    ]
    return checks


def report(old, author, outputs, gold):
    components = np.asarray([row["component"] for row in gold], dtype=np.int64)
    history = np.asarray([row["history_reserved"] for row in gold], dtype=bool)
    edits = np.asarray([row["edit_pattern"] for row in gold])
    all_pairs = np.ones(len(gold), dtype=bool)
    scopes = {"all_author_pairs": all_pairs, "history_connected": history, "outside_history": ~history}
    edit_scopes = {name: edits == name for name in EDIT_PATTERNS if bool((edits == name).any())}
    arrays, flags, models = {}, {}, {}
    for key, reader in outputs.items():
        arrays[key], flags[key] = score_model(old, author, reader, gold)
        models[key] = {scope: scores(arrays[key], flags[key], mask) for scope, mask in scopes.items()}
        models[key]["by_edit_type"] = {name: scores(arrays[key], flags[key], mask) for name, mask in edit_scopes.items()}
    arms = {}
    for arm in ("kam", "dot"):
        keys = [f"{seed}-lower_lr_kl05-{arm}" for seed in SEEDS]
        values = np.stack([arrays[key] for key in keys])
        stop_flags = np.stack([flags[key] for key in keys]).sum(axis=0)
        arms[arm] = values
        pooled = {scope: scores(values.mean(axis=0), stop_flags, mask) for scope, mask in scopes.items()}
        pooled["by_edit_type"] = {name: scores(values.mean(axis=0), stop_flags, mask)
                                  for name, mask in edit_scopes.items()}
        pooled["counts_are_summed_across_fixed_fits"] = 3
        models[arm + "_three_fit_pooled"] = pooled

    differences = arms["kam"] - arms["dot"]
    paired_robustness = differences[..., 2] - differences[..., 0]
    differences = np.concatenate((differences, paired_robustness[..., None]), axis=-1)
    contrasts = crossed_bootstrap(differences, components)
    return {"models": models, "paired_full_population": contrasts,
            "by_edit_type_descriptive": {name: descriptive(differences, mask, components)
                                         for name, mask in edit_scopes.items()},
            "all_edit_type_pair_counts": {name: int((edits == name).sum()) for name in EDIT_PATTERNS},
            "history_connected_descriptive": descriptive(differences, history, components),
            "outside_history_descriptive": descriptive(differences, ~history, components, removed_component_ranges=True),
            "decisions": gates(contrasts)}


def grade(args, *, expected_source_pin=FROZEN_SOURCE_PIN):
    require(args.source_pin == expected_source_pin, "source receipt is outside the independently reproduced freeze")
    signed_bytes(Path(__file__).with_name("STANDARD_EVALUATION.md"), PROTOCOL_PIN)
    amendment = {}
    amendment_path = getattr(args, "batch_amendment", None)
    if amendment_path is not None:
        signed_bytes(amendment_path, BATCH_AMENDMENT_PIN)
        amendment["batch_amendment_sha256"] = BATCH_AMENDMENT_PIN
    config, models, adapters, old = load_e314(args.e314_stage)
    source = source_receipt(args.source, args.source_pin, config)
    jobs = scheduler_jobs(args.job, models)
    receipts = commitments(args.manifest, args.manifest_pin, jobs, args.source_pin, amendment)
    predictions = checked_outputs(args.work, receipts, source, args.source_pin, config, adapters, amendment)
    author = pinned_author(args.author, config)
    gold = gold_rows(decode(signed_bytes(args.gold, source["gold_sha256"], private=True)))
    results = report(old, author, predictions, gold)
    result = BINDING | amendment | {
        "status": "complete", "e314_archive_sha256": E314_ARCHIVE, "e314_stage_manifest_sha256": E314_MANIFEST,
        "source_receipt_sha256": args.source_pin, "source_census_sha256": SOURCE_CENSUS_PIN,
        "blind_wire_sha256": source["blind_wire_sha256"], "gold_sha256": source["gold_sha256"],
        "external_output_manifest_sha256": args.manifest_pin, "author_grader_sha256": AUTHOR_PIN,
        "all_author_pairs": PAIRS, "source_components": COMPONENTS, "fixed_seeds": SEEDS,
        "history_connected_pairs": HISTORICAL_PAIRS, "outside_history_pairs": PAIRS - HISTORICAL_PAIRS,
        "outside_history_components": REMAINDER_COMPONENTS, "verified_reader_receipts": receipts,
        "native_geometry": source["geometry"], "prediction_rows_per_reader": source["geometry"]["rows"],
        "all_seven_native_readers_authenticated_before_gold": True,
        "author_and_independent_per_item_and_paired_metrics_agree": True,
        "includes_no_raw_predictions_labels_or_ids": True,
        "bootstrap": {"draws": DRAWS, "rng": "NumPy PCG64", "seed": BOOTSTRAP_SEED,
                      "paired_checkpoint_fits_and_complete_components": True, "row_weighted": True,
                      "interval": "paired percentile 95%"},
        "results": results,
    }
    if amendment:
        result["physical_batch_geometry"] = AMENDED_PHYSICAL_GEOMETRY | {
            "scored_rows": source["geometry"]["rows"], "scored_tail_rows": source["geometry"]["tail_batch_size"],
            "tail_native_duplicates_exact_in_all_seven_fits": True,
        }
    return result


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for key in ("e314-stage", "work", "source", "gold", "author", "out", "manifest"):
        parser.add_argument("--" + key, required=True, type=Path)
    for key in ("source-pin", "manifest-pin"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--batch-amendment", type=Path, help="Require the exact physical B8 repair for all seven fits")
    parser.add_argument("--job", action="append", required=True, help="Externally verified MODEL_KEY=SLURM_JOB_ID")
    args = parser.parse_args()
    require(not args.out.exists() and not args.out.is_symlink(), "grader requires a fresh output file")
    result = grade(args)
    payload = json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() + b"\n"
    with TemporaryDirectory(prefix=".pending-standard-contrast-", dir=args.out.parent) as temp:
        pending = Path(temp) / args.out.name
        with pending.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(pending, args.out)


if __name__ == "__main__":
    main()
