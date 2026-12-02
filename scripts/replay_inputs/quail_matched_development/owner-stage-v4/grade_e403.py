"""Authenticate every E403 reader and score owner-local QuAIL dev exact choices."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
import json
from math import exp, fsum, isfinite, log
import os
from pathlib import Path
import re
import random
import stat

import project_e403 as source_parser

from project_e403 import MODES, ROWS as QUESTIONS, STUDY, WIDTHS, require
SEEDS = (731201, 731211, 731221)
SLOTS = ("0-untouched-pretrained", *(f"{seed}-lower_lr_kl05-{arm}"
                                      for seed in SEEDS for arm in ("kam", "dot")))
BOOTSTRAP_SEED = 40331
BOOTSTRAP_DRAWS = 20_000
SUBTYPES = ("Temporal_order", "Event_duration")

PROTOCOL = "878627eab56069943b15d3aebbdbfcbed7b68a93818d46537ca6a01cc4f3bec7"
SOURCE_LOCK = "1d60247c28ee00765bd5fdc2adbfe6a229ae34891f8f12bfe1e41ed8897e1a1c"
GIT_BLOB = "f44b26a1df937e6e09f7083aaab7bef6cb23e238"
REGISTRY = "379f892c81f8141e230b9e8776c1a49478267e32a3de9a656c9ef4e04f126d52"
TOKENIZER_FILES = {
    "config.json": "2430cee764b6530ff8673cf9ba8561e1d5a33152d503cd0de909ff5718261441",
    "special_tokens_map.json": "462d91939dbc37178aa5a3eae7068d1990ccc92e09f288cc71f42cdf139d69cc",
    "tokenizer.json": "c05a3c2174e9edd5be19dc5a0748c42a9037bec2811ce062728bfd71f8702d78",
    "tokenizer_config.json": "f5ab4e87761aa98ebf26583956c4a1b74e2bbbff61ab13d5879e68106ff4dc94",
}
ANSWER_IDS = [362, 426, 356, 423]
CAP_BYTES = 16 * 1024**2
CHECKS = {"repeat_exact", "permutation_exact", "causal_future_exact", "visible_effect_positive",
          "valid_padding_positions_exact", "projection_decisions_exact", "finite_target_values"}
BINDING_FIELDS = {"study", "protocol_sha256", "source_sha256", "reader_receipt_sha256",
                  "stage_sha256", "wire_sha256", "slot", "model_key"}
HEX = re.compile(r"[0-9a-f]{64}\Z")
RUN_FILES = {"admission.json", "predictions.json", "terminal.json"}


def digest(data):
    return sha256(data).hexdigest()


def sha(value):
    return type(value) is str and HEX.fullmatch(value) is not None


def encode(value):
    return (json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"),
                       allow_nan=False) + "\n").encode()


def unique_object(pairs):
    value = dict(pairs)
    require(len(value) == len(pairs), "duplicate_owner_JSON_field")
    return value


def invalid_constant(_):
    raise ValueError("nonfinite_owner_JSON_constant")


def read_json(path, limit, pin, *, private=True):
    require(sha(pin), "invalid_expected_SHA256")
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as stream:
        attrs = os.fstat(stream.fileno())
        require(stat.S_ISREG(attrs.st_mode) and 0 < attrs.st_size <= limit, "invalid_owner_input_file")
        if private:
            require(attrs.st_uid == os.getuid() and not attrs.st_mode & 0o077, "unsafe_owner_file_mode")
        data = stream.read(attrs.st_size + 1)
    require(len(data) == attrs.st_size and digest(data) == pin, "owner_input_SHA256_or_byte_count_changed")
    value = json.loads(data, object_pairs_hook=unique_object, parse_constant=invalid_constant)
    require(encode(value) == data, "noncanonical_owner_input_JSON")
    return value


def write_new(path, value):
    data = encode(value)
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600), "wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    return digest(data)


def fields(value, expected):
    return type(value) is dict and value.keys() == set(expected)


def exact(value, expected):
    return type(value) is dict and all(key in value and value[key] == item and type(value[key]) is type(item)
                                      for key, item in expected.items())


def finite(value):
    try:
        return type(value) in (int, float) and isfinite(value)
    except OverflowError:
        return False


def memory(value):
    return (fields(value, ("peak_allocated_bytes", "peak_reserved_bytes"))
            and all(type(x) is int for x in value.values())
            and 0 < value["peak_allocated_bytes"] <= value["peak_reserved_bytes"] <= 80 * 1024**3)


def reader_receipt(path, pin, *, n):
    receipt = read_json(path, 20_000, pin)
    known = {"study": STUDY, "protocol_sha256": PROTOCOL, "source_lock_sha256": SOURCE_LOCK,
             "source_git_blob_sha1": GIT_BLOB, "tokenizer_files": TOKENIZER_FILES,
             "answer_token_ids": ANSWER_IDS, "rows": n * len(MODES), "answer_key_transferred": False}
    require(fields(receipt, known.keys() | {"source_sha256", "wire_sha256", "geometry"})
            and exact(receipt, known) and sha(receipt["source_sha256"]) and sha(receipt["wire_sha256"]),
            "reader_source_receipt_changed")
    geometry = receipt["geometry"]
    coordinates = list(product(MODES, WIDTHS))
    require(type(geometry) is list and 0 < len(geometry) <= len(coordinates), "invalid_reader_geometry")
    diagram = Counter()
    indices = []
    for lane in geometry:
        require(fields(lane, ("mode", "width", "rows", "batches")), "invalid_reader_geometry")
        mode, width, rows, batches = (lane[key] for key in ("mode", "width", "rows", "batches"))
        require(type(mode) is str and type(width) is type(rows) is type(batches) is int
                and (mode, width) in coordinates and 0 < rows <= n and batches == (rows + 7) // 8,
                "invalid_reader_geometry")
        indices.append(coordinates.index((mode, width)))
        diagram[mode] += rows
    require(indices == sorted(set(indices)) and diagram == dict.fromkeys(MODES, n),
            "nonunique_geometry_or_reader_denominator_changed")
    return receipt


def binding(receipt, receipt_pin, stage_pin, slot):
    return {"study": STUDY, "protocol_sha256": PROTOCOL, "source_sha256": receipt["source_sha256"],
            "reader_receipt_sha256": receipt_pin, "stage_sha256": stage_pin, "wire_sha256": receipt["wire_sha256"],
            "slot": slot, "model_key": SLOTS[slot]}


def check_seal_head(seal, receipt, receipt_pin, stage_pin, *, n):
    expected = {"study": STUDY, "protocol_sha256": PROTOCOL, "stage_sha256": stage_pin,
                "reader_receipt_sha256": receipt_pin, "registry_sha256": REGISTRY, "wire_sha256": receipt["wire_sha256"],
                "questions": n, "seven_frozen_readers_complete": True,
                "all_terminals_admitted_before_numeric_results": True,
                "author_labels_accessed_or_exported": False, "per_item_results_exported": False}
    require(fields(seal, expected.keys() | {"readers"}) and exact(seal, expected) and
            type(seal["readers"]) is list and len(seal["readers"]) == len(SLOTS), "prediction_only_seal_scope_changed")


def admit_terminal(path, record, expected, *, n):
    metrics = {"status": "complete", "rows": n * len(MODES), "native_key_accessed": False}
    require(fields(record, {"slot", "model_key", "terminal_sha256", "predictions_sha256", "admission_sha256",
                           "adapter_sha256", "frozen_model_sha256", "maximum_generated_reference_difference",
                           "generated_budget_s", "application_s", "memory", "scoring_s_per_mode"})
            and exact(record, {"slot": expected["slot"], "model_key": expected["model_key"]})
            and all(sha(record[key]) for key in ("terminal_sha256", "predictions_sha256", "admission_sha256")),
            "pre_key_reader_summary_changed")
    terminal = read_json(path, 16_384, record["terminal_sha256"])
    pins = {key: record[key] for key in ("predictions_sha256", "admission_sha256")}
    values = expected | metrics | pins
    require(fields(terminal, values) and exact(terminal, values), "scoring_terminal_binding_changed")


def admission(path, record, expected, geometry):
    result = read_json(path, 32_768, record["admission_sha256"])
    extras = {"qualification", "setup_s", "projected_s", "memory", "native_wire_opened_before_admission"}
    require(fields(result, BINDING_FIELDS | extras)
            and exact(result, expected | {"native_wire_opened_before_admission": False})
            and memory(result["memory"]) and finite(result["setup_s"]) and finite(result["projected_s"])
            and 0 < result["setup_s"] < result["projected_s"] <= 900
            and type(result["qualification"]) is list and len(result["qualification"]) == len(geometry),
            "generated_admission_changed")
    for lane, scope in zip(result["qualification"], geometry, strict=True):
        require(fields(lane, scope.keys() | {"checks", "reference_max_abs_error", "timed_seconds"})
                and exact(lane, scope) and fields(lane["checks"], CHECKS)
                and all(flag is True for flag in lane["checks"].values())
                and finite(lane["reference_max_abs_error"]) and 0 <= lane["reference_max_abs_error"] <= .125
                and type(lane["timed_seconds"]) is list and len(lane["timed_seconds"]) == 2
                and all(finite(x) and x > 0 for x in lane["timed_seconds"]), "generated_lane_admission_changed")
    projected = result["setup_s"] + 1.30 * sum(
        (lane["batches"] + 1) * max(lane["timed_seconds"]) for lane in result["qualification"]
    ) + 60
    require(projected == result["projected_s"] and exact(record, {
        "maximum_generated_reference_difference": max(lane["reference_max_abs_error"] for lane in result["qualification"]),
        "generated_budget_s": result["projected_s"],
    }), "generated_projection_arithmetic_changed")


def read_predictions(path, record, expected, geometry, *, n):
    result = read_json(path, CAP_BYTES, record["predictions_sha256"])
    extras = {"logits", "timing", "admission_sha256", "adapter_sha256", "frozen_model_sha256",
              "registry_sha256", "memory", "application_s"}
    require(fields(result, BINDING_FIELDS | extras)
            and exact(result, expected | {"admission_sha256": record["admission_sha256"], "registry_sha256": REGISTRY})
            and exact(result, {key: record[key] for key in ("adapter_sha256", "frozen_model_sha256", "memory", "application_s")})
            and memory(result["memory"]) and finite(result["application_s"]) and 0 < result["application_s"] <= 1120
            and sha(result["frozen_model_sha256"])
            and (result["adapter_sha256"] is None if expected["slot"] == 0 else sha(result["adapter_sha256"])),
            "frozen_prediction_binding_or_resources_changed")
    timing = result["timing"]
    require(type(timing) is list and len(timing) == len(geometry), "observed_timing_roster_changed")
    by_mode = dict.fromkeys(MODES, 0.0)
    for row, lane in zip(timing, geometry, strict=True):
        common = {k: lane[k] for k in ("mode", "width", "batches")}
        require(fields(row, common.keys() | {"summed_seconds", "first_batch_exact"})
                and exact(row, common | {"first_batch_exact": True})
                and finite(row["summed_seconds"]) and row["summed_seconds"] > 0, "observed_timing_or_first_repeat_changed")
        by_mode[row["mode"]] += row["summed_seconds"]
    require(record["scoring_s_per_mode"] == by_mode, "sealed_timing_sum_changed")
    return prediction_coordinates(result["logits"], geometry, n=n)


def prediction_coordinates(rows, geometry, *, n):
    require(type(rows) is list and len(rows) == n * len(MODES), "prediction_denominator_changed")
    positions, numeric = [], [[] for _ in range(n)]
    observed = Counter()
    for row, (ordinal, mode) in zip(rows, product(range(n), MODES), strict=True):
        require(fields(row, ("ordinal", "mode", "bucket", "logits"))
                and exact(row, {"ordinal": ordinal, "mode": mode})
                and type(row["bucket"]) is int and row["bucket"] in WIDTHS
                and type(row["logits"]) is list and len(row["logits"]) == 4
                and all(finite(value) and abs(value) <= 3.4028234663852886e38 for value in row["logits"]),
                "invalid_or_repeated_prediction_coordinate")
        observed[mode, row["bucket"]] += 1
        positions.append(row["bucket"])
        numeric[ordinal].append(row["logits"])
    require(observed == {(lane["mode"], lane["width"]): lane["rows"] for lane in geometry}, "prediction_lane_census_changed")
    return numeric, positions


def reopen_scores(args, registry, *, n):
    require(sha(args.stage_sha256), "invalid_held_stage_pin")
    receipt = reader_receipt(args.reader_receipt, args.receipt_sha256, n=n)
    seal = read_json(args.seal, 65_536, args.seal_sha256, private=False)
    check_seal_head(seal, receipt, args.receipt_sha256, args.stage_sha256, n=n)
    require(args.results.is_dir() and not args.results.is_symlink() and
            {p.name for p in args.results.iterdir()} == {f"run-{i:02d}" for i in range(len(SLOTS))},
            "seven_result_directories_required")
    jobs = []
    for slot, record in enumerate(seal["readers"]):
        folder = args.results / f"run-{slot:02d}"
        require(folder.is_dir() and not folder.is_symlink() and {p.name for p in folder.iterdir()} == RUN_FILES,
                "result_directory_scope_changed")
        expected = binding(receipt, args.receipt_sha256, args.stage_sha256, slot)
        admit_terminal(folder / "terminal.json", record, expected, n=n)
        model = registry[expected["model_key"]]
        require(record["adapter_sha256"] == model["adapter_sha256"] and
                record["frozen_model_sha256"] == digest(model["model_fingerprints"].encode()),
                "frozen_registry_model_identity")
        jobs.append((folder, record, expected))

    scores, initial_geometry = [], None
    for folder, record, expected in jobs:
        admission(folder / "admission.json", record, expected, receipt["geometry"])
        numeric, geometry = read_predictions(folder / "predictions.json", record, expected, receipt["geometry"], n=n)
        if initial_geometry is None:
            initial_geometry = geometry
        require(geometry == initial_geometry, "reader_score_ordinal_geometry_differs_across_checkpoints")
        scores.append(numeric)
    require(len({row["frozen_model_sha256"] for row in seal["readers"]}) == 1
            and len({row["adapter_sha256"] for row in seal["readers"][1:]}) == 6, "checkpoint_pairing_changed")
    return scores, receipt, seal, initial_geometry


def source_index(args, receipt, lock, score_buckets, *, questions=QUESTIONS,
                 contexts=source_parser.CONTEXTS, components=source_parser.COMPONENTS):
    root = args.owner
    role = lock["objects"]["author_blind"]
    expected = {"study": STUDY, "protocol_sha256": PROTOCOL, "source_lock_sha256": SOURCE_LOCK,
                "source_technical_sha256": source_parser.TECHNICAL_SHA,
                "source_sha256": receipt["source_sha256"], "source_git_blob_sha1": role["git_blob_sha1"],
                "source_bytes": role["bytes"], "source_role": "official-quail-v1.3-leaderboard-dev-questions",
                "native_questions": questions, "author_contexts": contexts, "context_components": components,
                "reader_receipt_sha256": args.receipt_sha256, "blind_wire_sha256": receipt["wire_sha256"],
                "author_key_opened": False, "rich_dev_opened": False,
                "projector_sha256": digest(Path(source_parser.__file__).read_bytes())}
    safe = read_json(root / "source.safe.json", 32768, args.source_sha256)
    extra = {"owner_index_sha256", "duplicate_option_string_questions", "blind_author_types_available",
             "blind_temporal_counts"}
    require(fields(safe, expected.keys() | extra) and exact(safe, expected)
            and sha(safe["owner_index_sha256"]) and type(safe["duplicate_option_string_questions"]) is int
            and 0 <= safe["duplicate_option_string_questions"] <= questions
            and type(safe["blind_author_types_available"]) is bool, "owner_source_bundle_changed")
    raw_wire = read_json(root / "reader-stage/blind-wire.json", 128 * 1024**2, receipt["wire_sha256"])
    require(type(raw_wire) is list and source_parser.geometry(raw_wire, questions) == receipt["geometry"],
            "independent_original_wire_geometry")
    measured = [next(width for width in WIDTHS if width >= len(row["tokens"])) for row in raw_wire]
    require(measured == score_buckets, "prediction_buckets_disagree_with_original_wire")
    binding = {name: safe[name] for name in ("study", "protocol_sha256", "source_lock_sha256", "source_sha256",
                                            "source_git_blob_sha1", "reader_receipt_sha256")}
    binding["wire_sha256"] = receipt["wire_sha256"]
    index = read_json(root / "owner-private/dev-index.private.json", 2 * 1024**2, safe["owner_index_sha256"])
    require(fields(index, binding.keys() | {"rows"}) and exact(index, binding)
            and type(index["rows"]) is list and len(index["rows"]) == questions, "owner_index_binding_changed")
    seen_qid, groups, author_groups = set(), {}, {}
    author_text = {}
    for ordinal, row in enumerate(index["rows"]):
        required = {"ordinal", "author_id", "context_id", "input_sha256", "context_sha256", "component",
                    "author_component", "question_type", "domain"}
        require(fields(row, required) and exact(row, {"ordinal": ordinal})
                and type(row["author_id"]) is str and type(row["context_id"]) is str
                and row["author_id"].rpartition("_")[0] == row["context_id"]
                and row["author_id"] not in seen_qid and sha(row["input_sha256"]) and sha(row["context_sha256"])
                and type(row["component"]) is int
                and row["component"] == groups.setdefault(row["context_sha256"], len(groups))
                and type(row["author_component"]) is int
                and row["author_component"] == author_groups.setdefault(row["context_id"], len(author_groups))
                and author_text.setdefault(row["context_id"], row["context_sha256"]) == row["context_sha256"]
                and (row["domain"] is None or type(row["domain"]) is str)
                and (row["question_type"] is None or type(row["question_type"]) is str),
                "owner_original_ordinal_or_group_changed")
        seen_qid.add(row["author_id"])
    require(len(groups) == components and len(author_groups) == contexts, "owner_context_count_changed")
    return index["rows"], safe


def exact_zero_based_digit(value):
    return type(value) is str and value in ("0", "1", "2", "3")


def parse_keys(author_key, qids, *, categories=9):
    grouped = source_parser.decode(author_key)
    require(type(grouped) is dict and len(grouped) == categories, "author_key_identity_or_denominator")
    key, question_types = {}, {}
    for category, group in grouped.items():
        require(type(category) is str and bool(category) and type(group) is dict
                and bool(group), "author_key_identity_or_denominator")
        for qid, value in group.items():
            require(qid not in key and exact_zero_based_digit(value), "author_key_identity_or_denominator")
            key[qid], question_types[qid] = int(value), category
    require(set(key) == set(qids), "author_key_identity_or_denominator")
    return key, question_types


def parse_author_rich(raw, **geometry):
    lines = raw.split(b"\n")
    if lines and lines[-1] == b"":
        lines.pop()
    require(all(0 < len(line) <= 24_000 for line in lines), "official-row-denominator-or-line-bound")
    normalized = []
    for line in lines:
        item = source_parser.decode(line)
        require(type(item) is dict and exact_zero_based_digit(item.get("correct_answer_id")),
                "author-rich-gold-identity")
        item["correct_answer_id"] = int(item["correct_answer_id"])
        normalized.append((json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))
    return source_parser.parse(b"".join(normalized), rich=True, **geometry)


def join_labels(index, key, rich, question_types):
    by_id = {item.qid: item for item in rich}
    require(set(by_id) == set(key) == set(question_types) and len(rich) == len(index),
            "rich_and_blind_author_scope_disagrees")
    output = []
    for row in index:
        qid = row["author_id"]
        witness = by_id[qid]
        context_ok = (row["context_id"] == witness.context_id and row["input_sha256"] == witness.input_commit()
                      and row["context_sha256"] == digest(witness.context.encode("utf-8")))
        type_ok = row["question_type"] is None or row["question_type"] == witness.question_type
        domain_ok = row["domain"] is None or row["domain"] == witness.domain
        require(context_ok and type_ok and domain_ok and key[qid] == witness.gold
                and question_types[qid] == witness.question_type,
                "author_key_or_exact_option_witness_disagrees")
        output.append((key[qid], row["component"], witness.question_type, witness.domain,
                       row["author_component"]))
    types = Counter(row[2] for row in output)
    domains = Counter(row[3] for row in output)
    require(len(types) == 9 and len(domains) == 4 and all(types[kind] > 0 for kind in SUBTYPES),
            "author_type_or_domain_coverage")
    return output


def score(row, gold):
    def aligned(scores, mode):
        return [scores[i] for i in source_parser.MIRROR] if mode.endswith("-mirror") else scores

    accuracy, nll = {}, {}
    for logits, mode in zip(row, MODES, strict=True):
        original = aligned(logits, mode)
        decision = max(range(4), key=lambda i: (original[i], -i))
        accuracy[mode] = int(decision == gold)
        top = max(original)
        nll[mode] = log(fsum(exp(value - top) for value in original)) + (top - original[gold])
    return (
        accuracy["full-native"], accuracy["full-mirror"], accuracy["hide-native"], accuracy["hide-mirror"],
        int(accuracy["full-native"] and accuracy["full-mirror"]),
        int(accuracy["hide-native"] and accuracy["hide-mirror"]),
        nll["full-native"], nll["full-mirror"], nll["hide-native"], nll["hide-mirror"],
        accuracy["full-native"] - accuracy["hide-native"],
    )


POINT_NAMES = ("full_native_accuracy", "full_mirror_accuracy", "hide_native_accuracy", "hide_mirror_accuracy",
               "strict_both_full_layouts", "strict_both_hide_layouts", "full_native_choice_nll",
               "full_mirror_choice_nll", "hide_native_choice_nll", "hide_mirror_choice_nll",
               "full_native_minus_hide_native_accuracy")


def points(rows, indices):
    out = {"questions": len(indices)}
    if not indices:
        return out
    out.update({name: fsum(rows[i][j] for i in indices) / len(indices) for j, name in enumerate(POINT_NAMES)})
    return out


def percentile(values, p):
    location = (len(values) - 1) * p
    lo = int(location)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (location - lo) * (values[hi] - values[lo])


def estimate(rows, picks):
    return fsum(rows[i] for i in picks) / len(picks) if picks else None


def paired_bootstrap(by_group, row_differences, scopes, *, draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED):
    """Use one shared set of context multiplicities for every prespecified contrast."""
    names = tuple(scopes)
    groups, sample_count = [], len(by_group)
    sets = {name: set(rows) for name, rows in scopes.items()}
    for component, rows in sorted(by_group.items()):
        group = []
        for name in names:
            subset = [i for i in rows if i in sets[name]]
            a = fsum(row_differences[i][0] for i in subset)
            b = fsum(row_differences[i][1] for i in subset)
            group.append((len(subset), a, b))
        groups.append(group)
    variables = ("native_accuracy_delta", "architecture_visibility_did")
    sampled = defaultdict(list)
    rng = random.Random(seed)
    for _ in range(draws):
        multiplicities = Counter(rng.randrange(sample_count) for _ in range(sample_count))
        endpoints = {}
        for pos, name in enumerate(names):
            denom = sum(times * groups[j][pos][0] for j, times in multiplicities.items())
            if denom:
                endpoints[name] = tuple(fsum(times * groups[j][pos][metric] for j, times in multiplicities.items())
                                        / denom for metric in (1, 2))
                for key, val in zip(variables, endpoints[name], strict=True):
                    sampled[(name, key)].append(val)
        for subtype in SUBTYPES:
            rest = f"not_{subtype}"
            if subtype in endpoints and rest in endpoints:
                sampled[(subtype, "subtype_vs_rest_visibility_interaction")].append(
                    endpoints[subtype][1] - endpoints[rest][1])
    result = {}
    for (scope, variable), values in sampled.items():
        values.sort()
        result.setdefault(scope, {})[variable] = {
            "interval_95": [percentile(values, 0.025), percentile(values, 0.975)],
            "draws_with_defined_denominator": len(values),
        }
    return result


def aggregate(scores, key, *, draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED):
    require(len(scores) == len(SLOTS) and all(len(model) == len(key) for model in scores),
            "complete_grade_denominator")
    values = [[score(row, labels[0]) for row, labels in zip(model, key, strict=True)]
              for model in scores]
    cohort = list(range(len(key)))
    scopes = {"all": cohort}
    for category in SUBTYPES:
        scopes[category] = [i for i, row in enumerate(key) if row[2] == category]
        scopes[f"not_{category}"] = [i for i, row in enumerate(key) if row[2] != category]
        require(bool(scopes[category]) and bool(scopes[f"not_{category}"]), "subtype_has_no_reference")
    source_group = defaultdict(list)
    author_group = defaultdict(list)
    for i, (_, component, _, _, author_component) in enumerate(key):
        source_group[component].append(i)
        author_group[author_component].append(i)
    differences = []
    for j in range(3):
        kam, dot = values[2*j+1], values[2*j+2]
        differences.append([(a[0] - b[0], a[-1] - b[-1]) for a, b in zip(kam, dot, strict=True)])
    mean_difference = [(fsum(row[0] for row in paired) / 3, fsum(row[1] for row in paired) / 3)
                       for paired in zip(*differences, strict=True)]
    out = {"data_units": "Accuracy changes are fractions. Multiply by 100 for percentage points.",
           "questions": len(cohort), "exact_text_components": len(source_group),
           "author_contexts": len(author_group),
           "bootstrap_draws": draws, "bootstrap_seed": seed, "prespecified_scope_results": {},
           "question_type_counts": dict(sorted(Counter(row[2] for row in key).items())),
           "source_domain_counts": dict(sorted(Counter(row[3] for row in key).items()))}
    intervals = paired_bootstrap(source_group, mean_difference, scopes, draws=draws, seed=seed)
    author_intervals = paired_bootstrap(author_group, mean_difference, scopes, draws=draws, seed=seed)
    require(all(intervals.get("all", {}).get(name, {}).get("draws_with_defined_denominator") == draws
                and author_intervals.get("all", {}).get(name, {}).get("draws_with_defined_denominator") == draws
                for name in ("native_accuracy_delta", "architecture_visibility_did")),
            "incomplete_primary_bootstrap")

    def effects(index, values):
        return {"native_accuracy_delta": estimate([v[0] for v in values], index),
                "architecture_visibility_did": estimate([v[1] for v in values], index)}

    for name in ("all", *SUBTYPES):
        indices = scopes[name]
        model_points = {model: points(rows, indices) for model, rows in zip(SLOTS, values, strict=True)}
        counts = len({key[i][1] for i in indices})
        means = effects(indices, mean_difference)
        if name != "all":
            means["subtype_vs_rest_visibility_interaction"] = (
                means["architecture_visibility_did"]
                - effects(scopes[f"not_{name}"], mean_difference)["architecture_visibility_did"])
        out["prespecified_scope_results"][name] = {
            "questions": len(indices), "represented_contexts": counts,
            "represented_author_contexts": len({key[i][4] for i in indices}), "model_scores": model_points,
            "fixed_seed_mean_deltas": means,
            "paired_by_seed": {str(s): effects(indices, raw) for s, raw in zip(SEEDS, differences, strict=True)},
            "paired_whole_context_bootstrap": intervals.get(name, {}),
            "author_context_bootstrap_sensitivity": author_intervals.get(name, {}),
        }
    return out


def verified_registry(path):
    raw = path.read_bytes()
    require(digest(raw) == REGISTRY, "registered_checkpoint_digest")
    registry = json.loads(raw)["models"]
    require(set(registry) == set(SLOTS), "registered_checkpoint_compare_roster")
    return registry


def grade(args):
    lock = source_parser.stage()
    grade_note = digest(source_parser.HERE.joinpath("TECHNICAL_E403_GRADE_V4.md").read_bytes())
    require(grade_note == "0a13b4352ccb7e696cc077d846945dd86ed6b36190684ee6e46115c66add1a8c", "grade_v4_technical_digest")
    registry = verified_registry(args.checkpoint_registry)
    scores, receipt, seal, buckets = reopen_scores(args, registry, n=QUESTIONS)
    index, safe = source_index(args, receipt, lock, buckets)
    raw_key = source_parser.author_bytes(args.author_key, lock["objects"]["author_key"])
    key, question_types = parse_keys(raw_key, [row["author_id"] for row in index])
    raw_rich = source_parser.author_bytes(args.author_rich, lock["objects"]["author_rich"])
    rich = parse_author_rich(raw_rich)
    key_rows = join_labels(index, key, rich, question_types)
    type_receipt = {"question_type_counts": dict(sorted(Counter(row[2] for row in key_rows).items())),
                    "represented_contexts": {kind: len({row[1] for row in key_rows if row[2] == kind})
                                             for kind in SUBTYPES}}
    if safe["blind_author_types_available"]:
        require(safe["blind_temporal_counts"] == {name: type_receipt["question_type_counts"][name]
                                                  for name in SUBTYPES}, "blind_and_rich_type_counts_disagree")
    # Counts are committed separately before any category score file is emitted.
    pregrade = {"study": STUDY, "protocol_sha256": PROTOCOL, "source_safe_sha256": args.source_sha256,
                "reader_seal_sha256": args.seal_sha256, "author_key_sha256": digest(raw_key),
                "rich_dev_sha256": digest(raw_rich), "counts": type_receipt}
    pregrade_pin = write_new(args.count_output, pregrade)
    report = {"study": STUDY, "protocol_sha256": PROTOCOL, "source_lock_sha256": SOURCE_LOCK,
              "source_technical_sha256": source_parser.TECHNICAL_SHA,
              "grade_v4_technical_sha256": grade_note,
              "source_safe_sha256": args.source_sha256, "reader_seal_sha256": args.seal_sha256,
              "reader_stage_sha256": args.stage_sha256, "reader_receipt_sha256": args.receipt_sha256,
              "checkpoint_registry_sha256": REGISTRY, "author_key_sha256": digest(raw_key),
              "rich_dev_sha256": digest(raw_rich), "count_receipt_sha256": pregrade_pin,
              "terminal_sha256": [rec["terminal_sha256"] for rec in seal["readers"]],
              "source_labels_opened_after_all_authentications": True, "source_role": "official-quail-v1.3-dev",
              "per_item_native_values_exported": False, "results": aggregate(scores, key_rows)}
    return write_new(args.output, report)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("owner", "results", "reader-receipt", "seal", "checkpoint-registry", "author-key",
                 "author-rich", "output", "count-output"):
        cli.add_argument("--" + name, required=True, type=Path)
    for name in ("stage-sha256", "source-sha256", "receipt-sha256", "seal-sha256"):
        cli.add_argument("--" + name, required=True)
    try:
        print(grade(cli.parse_args()))
    except source_parser.Stop as error:
        raise SystemExit(str(error)) from None
    except (OSError, RuntimeError, ValueError, KeyError, TypeError):
        raise SystemExit("owner-grade-local-input-failed") from None


if __name__ == "__main__":
    main()
