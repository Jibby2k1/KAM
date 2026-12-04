"""Authenticate and grade the owner-held western NOAA reader competence tape."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random

from materialize_development import (
    ASSIGNMENT_SHA256, CAPACITY_SHA256, METADATA_SHA256, PACKET_SET_SHA256,
    PROTOCOL as RELEASE_PROTOCOL, encode, private_directory, read_private, write_private,
)
from qualify import digest, is_checkerboard
from reader_tokens import CONFIG_PIN, EVIDENCE_PIN, REQUESTS_PIN, TOKENIZER_PIN, validate as validate_worker
from run_development_reader import CONTROLS, MODEL_RECEIPT, READER_PROTOCOL, SCORE_STUDY, VIEWS, is_digest, validate_wire


STUDY = "kam-noaa-western-development-reader-competence-v1"
LANES = ("diagnostic", "filler")
ENDPOINTS = ("recorded_zero", "at_least_1_mm")
SOURCE_FILES = {"worker/evidence.json", "worker/requests.json", "custody/source_key.json", "custody/grade_key.json"}
BOOTSTRAP_DRAWS = 10000
BOOTSTRAP_SEED = 134566
VIEWS_PER_CONTEXT = 4
MIRRORS = 2
CONTEXTS_PER_LANE = 14
ROSTER_SHA256 = "8a83400b82b7d17216aa755d056c095c9a130a9de44aa8321024a4d8bc51b235"
WIRE_SHA256 = "e5f719ac1c00c7d153a90a301f2588f81438b2fab5640c2936b7cac0efb0ffe8"
RENDERER_SHA256 = "ed9296769cc162990181e8853f79b8a0c08b86986eca1fff628a378ec7d835af"


def fields(record, expected):
    if not isinstance(record, dict) or set(record) != expected:
        raise ValueError("a reader input object has missing or unexpected fields")


def authenticated(path, expected, cap):
    if not is_digest(expected):
        raise ValueError("a sealed reader digest is missing or is not lowercase SHA-256")
    raw = read_private(path, cap)
    if digest(raw) != expected:
        raise ValueError(f"input failed its pre-existing SHA-256 pin: {path.name}")
    return json.loads(raw)


def admit_release(release, pinned_grade=None):
    pins = release.get("output_sha256")
    if (release.get("protocol") != RELEASE_PROTOCOL or release.get("release_created") is not True
            or release.get("world") != "observed" or release.get("pre_value_metadata_sha256") != METADATA_SHA256
            or release.get("public_capacity_sha256") != CAPACITY_SHA256
            or release.get("metadata_packet_set_sha256") != PACKET_SET_SHA256
            or release.get("assignment_sha256") != ASSIGNMENT_SHA256
            or release.get("ordered_roster_sha256") != ROSTER_SHA256 or release.get("complete_contexts") != 28
            or release.get("individual_query_views") != VIEWS or release.get("verified_response_packets") != 18
            or release.get("verified_response_bytes") != 1074932
            or not isinstance(pins, dict) or set(pins) != SOURCE_FILES or not all(map(is_digest, pins.values()))
            or pins["worker/evidence.json"] != EVIDENCE_PIN or pins["worker/requests.json"] != REQUESTS_PIN):
        raise ValueError("this owner release does not match the locked NOAA source and reader inputs")
    if pinned_grade is not None and pins["custody/grade_key.json"] != pinned_grade:
        raise ValueError("the separately sealed grade-key pin disagrees with the frozen owner release")
    return pins


def typed_key(grade, evidence, requests):
    typed, views = validate_worker(evidence, requests)
    fields(grade, {"views"})
    if not isinstance(grade["views"], list) or len(grade["views"]) != VIEWS:
        raise ValueError("the owner grading tape must have exactly 112 views")
    observation = {(row["context_id"], tuple(item["scope"])): item["observation_id"]
                   for row in evidence["contexts"] for item in row["observations"]}
    result, lane_by_context = {}, {}
    for row in grade["views"]:
        fields(row, {"view_id", "context_id", "source_lane", "world", "answer_endpoint", "evidence_observation_id"})
        view_id, context, lane = row["view_id"], row["context_id"], row["source_lane"]
        if (view_id not in views or view_id in result or views[view_id][0] != context
                or lane not in LANES or row["world"] != "observed" or row["answer_endpoint"] not in ENDPOINTS):
            raise ValueError("the owner grader contains duplicate, unlinked, or unsupported views")
        scope = views[view_id][1]
        wet = typed[context][scope] > 0
        if (row["evidence_observation_id"] != observation[context, scope]
                or row["answer_endpoint"] != ENDPOINTS[wet] or lane_by_context.setdefault(context, lane) != lane):
            raise ValueError("the owner grader disagrees with the verified worker observation, endpoint, or lane")
        result[view_id] = context, scope, lane, wet
    if result.keys() != views.keys() or Counter(lane_by_context.values()) != {lane: CONTEXTS_PER_LANE for lane in LANES}:
        raise ValueError("the grader did not preserve the exact two 14-context cohorts")
    for context, native in typed.items():
        pattern = tuple(tuple(native[s, d] > 0 for s in range(2)) for d in range(2))
        if is_checkerboard(pattern) != (lane_by_context[context] == "diagnostic"):
            raise ValueError("an owner cohort lost its registered natural checkerboard or filler shape")
    return result


def checked_scores(raw, wire, key, wire_sha):
    fields(raw, {"study", "wire_sha256", "source_pins", "protocol_sha256", "model_receipt_sha256",
                 "gpu", "job", "records"})
    if (raw["study"] != SCORE_STUDY or raw["wire_sha256"] != wire_sha or raw["source_pins"] != wire["pins"]
            or raw["protocol_sha256"] != READER_PROTOCOL or raw["model_receipt_sha256"] != MODEL_RECEIPT
            or not isinstance(raw["job"], str) or not raw["job"].isascii() or not raw["job"].isdigit()
            or not isinstance(raw["gpu"], str) or not raw["gpu"].isprintable() or not 1 <= len(raw["gpu"]) <= 100):
        raise ValueError("the sealed worker tape does not match the native reader protocol, wire, or job")
    if not isinstance(raw["records"], list) or len(raw["records"]) != VIEWS:
        raise ValueError("the sealed worker tape must contain exactly 112 ordered rows")
    if {row["id"] for row in wire["rows"]} != key.keys():
        raise ValueError("the sealed token wire and owner grader contain different views")

    oriented = {lane: defaultdict(dict) for lane in LANES}
    for source, row in zip(wire["rows"], raw["records"], strict=True):
        fields(row, {"id", "margins"})
        view_id = source["id"]
        if row["id"] != view_id:
            raise ValueError("worker scores are not the exact sealed wire roster in wire order")
        fields(row["margins"], set(CONTROLS))
        context, scope, lane, wet = key[view_id]
        scores = {}
        for control, pair in row["margins"].items():
            if (not isinstance(pair, list) or len(pair) != MIRRORS
                    or any(type(value) not in (int, float) or not math.isfinite(value) for value in pair)):
                raise ValueError("each sealed score row must contain two finite native margins")
            # Wire order zero has A=zero, B=wet. Order one reverses A/B.
            scores[control] = tuple(value if wet != bool(i) else -value for i, value in enumerate(pair))
        oriented[lane][context][scope] = scores
    return oriented


def interval(values, draws):
    estimates = sorted(sum(values[i] for i in sample) / len(sample) for sample in draws)
    tail = (len(estimates) - 1) * .025
    return [estimates[math.floor(tail)], estimates[math.ceil(len(estimates) - 1 - tail)]]


def count_readout(counts, denominator, draws):
    correct, total = sum(counts), len(counts) * denominator
    return {"correct": correct, "total": total, "accuracy": correct / total,
            "context_bootstrap95_pointwise": interval([value / denominator for value in counts], draws)}


def summarize_lane(contexts, lane_index):
    rows = [scopes for _, scopes in sorted(contexts.items())]
    n = len(rows)
    if n != CONTEXTS_PER_LANE or any(len(row) != VIEWS_PER_CONTEXT for row in rows):
        raise ValueError("the paired analysis lost a context or one of its four scopes")
    randomizer = random.Random(BOOTSTRAP_SEED + lane_index)
    draws = [tuple(randomizer.randrange(n) for _ in range(n)) for _ in range(BOOTSTRAP_DRAWS)]
    results, statistics = {}, {}
    for control in CONTROLS:
        entries = [[scores[control] for _, scores in sorted(row.items())] for row in rows]
        by_order = [[sum(pair[i] > 0 for pair in context) for context in entries] for i in range(MIRRORS)]
        pooled = [sum(pair) for pair in zip(*by_order, strict=True)]
        paired = [sum(all(value > 0 for value in pair) for pair in context) for context in entries]
        strict = [int(count == VIEWS_PER_CONTEXT) for count in paired]
        margin = [[value for pair in context for value in pair] for context in entries]
        margin_mean = [math.fsum(context) / (VIEWS_PER_CONTEXT * MIRRORS) for context in margin]
        results[control] = {
            "strict_contexts": count_readout(strict, 1, draws),
            "strict_both_order_queries": count_readout(paired, VIEWS_PER_CONTEXT, draws),
            "pooled_presentations": count_readout(pooled, VIEWS_PER_CONTEXT * MIRRORS, draws),
            "per_order": [count_readout(counts, VIEWS_PER_CONTEXT, draws) for counts in by_order],
            "tied_presentations": sum(value == 0 for context in margin for value in context),
            "mean_oriented_margin": math.fsum(margin_mean) / n,
        }
        statistics[control] = {"strict_context_accuracy": strict,
                               "pooled_accuracy": [count / (VIEWS_PER_CONTEXT * MIRRORS) for count in pooled],
                               "mean_oriented_margin": margin_mean}
    paired_effects = {}
    for metric, full in statistics["full"].items():
        difference = [right - left for left, right in zip(statistics["target_only"][metric], full, strict=True)]
        paired_effects[metric] = {"estimate": math.fsum(difference) / n,
                                  "context_bootstrap95_pointwise": interval(difference, draws)}
    before, after = (statistics[condition]["strict_context_accuracy"] for condition in CONTROLS)
    return {"contexts": n, "individual_queries": n * VIEWS_PER_CONTEXT, "controls": results,
            "full_minus_target_only": paired_effects,
            "strict_context_transitions": {
                "target_only_pass_full_fail": sum(left and not right for left, right in zip(before, after, strict=True)),
                "target_only_fail_full_pass": sum(not left and right for left, right in zip(before, after, strict=True)),
            }}


def reduce(raw, wire, grade, evidence, requests, wire_sha):
    validate_wire(wire)
    key = typed_key(grade, evidence, requests)
    scored = checked_scores(raw, wire, key, wire_sha)
    outcomes = {lane: summarize_lane(scored[lane], index) for index, lane in enumerate(LANES)}
    diagnostic = outcomes["diagnostic"]["controls"]
    target_strict = diagnostic["target_only"]["strict_contexts"]["correct"]
    full_strict = diagnostic["full"]["strict_contexts"]["correct"]
    full_pooled = diagnostic["full"]["pooled_presentations"]
    conditions = {
        "target_only_strict_at_least_12_of_14": target_strict >= 12,
        "full_strict_at_least_10_of_14": full_strict >= 10,
        "full_pooled_at_least_90_percent": 10 * full_pooled["correct"] >= 9 * full_pooled["total"],
    }
    return {
        "decision": "competence_pass" if all(conditions.values()) else "competence_stop",
        "criteria": conditions,
        "typed_endpoint_and_evidence_scope_agreement": {"correct": len(key), "total": VIEWS},
        "cohorts": outcomes, "independent_role_opened": False,
        "interval_method": {"name": "pointwise percentile bootstrap over whole contexts",
                            "draws": BOOTSTRAP_DRAWS, "initial_seed": BOOTSTRAP_SEED,
                            "fixed_fit_and_development_only": True},
    }


def run(args):
    if args.wire_sha256 != WIRE_SHA256:
        raise ValueError("the supplied wire digest differs from the published sealed reader wire")
    for directory in (args.raw_scores.parent, args.wire.parent, args.release_dir,
                      args.release_dir / "worker", args.release_dir / "custody"):
        private_directory(directory)
    raw = authenticated(args.raw_scores, args.raw_sha256, 4 * 1024 * 1024)
    wire = authenticated(args.wire, args.wire_sha256, 8 * 1024 * 1024)
    release = authenticated(args.release_dir / "custody/release.private.json", args.release_sha256, 64 * 1024)
    pins = admit_release(release, args.grade_key_sha256)
    expected = {
        "evidence_sha256": pins["worker/evidence.json"], "requests_sha256": pins["worker/requests.json"],
        "tokenizer_sha256": TOKENIZER_PIN, "tokenizer_config_sha256": CONFIG_PIN,
        "renderer_sha256": RENDERER_SHA256,
    }
    if any(wire["pins"].get(key) != value for key, value in expected.items()):
        raise ValueError("the sealed token wire does not bind the frozen source release or Llama tokenizer")
    evidence = authenticated(args.release_dir / "worker/evidence.json", expected["evidence_sha256"], 512 * 1024)
    requests = authenticated(args.release_dir / "worker/requests.json", expected["requests_sha256"], 512 * 1024)
    grade = authenticated(args.release_dir / "custody/grade_key.json", pins["custody/grade_key.json"], 512 * 1024)
    outcome = reduce(raw, wire, grade, evidence, requests, args.wire_sha256)
    report = {"study": STUDY, "worker_scores_sha256": args.raw_sha256, "wire_sha256": args.wire_sha256,
              "source_release_sha256": args.release_sha256, "source_grade_key_sha256": pins["custody/grade_key.json"],
              "source_pins": wire["pins"], "reader_protocol_sha256": READER_PROTOCOL, "model_receipt_sha256": MODEL_RECEIPT,
              "job": raw["job"], "gpu": raw["gpu"],
              "wire_option_order": [list(ENDPOINTS), list(reversed(ENDPOINTS))]} | outcome
    write_private(args.output, encode(report))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("raw-scores", "wire", "release-dir", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    for key in ("raw-sha256", "wire-sha256", "release-sha256"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--grade-key-sha256")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
