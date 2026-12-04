#!/usr/bin/env python3
"""Authenticate and intersect the three fixed, outcome-free Native NQ dose reports."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import re


PROTOCOL_SHA256 = "41642a5d5fa6cedd1cf43d114d4a4090fa185d1a19b503213a1bdff2315244d1"
PREDECESSOR_SHA256 = "df861528b8b3947a9b558e1244d24a01bd9a3b9578d9e044a8a4e80cf986c98a"
SEEDS = (731201, 731211, 731221)
ARMS = ("top4-linear", "top4-silu")
AGES = (64, 256)
STATES = tuple(f"{arm}-{age}" for arm in ARMS for age in AGES)
BANKS = ("W", "C")
HOSTS = ("removed", "sham")
DIRECTIONS = ("x", "u")
BANDS = ("2k-4k", "4k-8k")
DOSES = ("low", "high")
RAYS = 32
SELECTIONS = 64
PRIVATE = "kam-nq-matched-source-dose-engineering-seed-private-v1"
SAFE = "kam-nq-matched-source-dose-engineering-seed-safe-v1"
POOLED = "kam-nq-matched-source-dose-engineering-pooled-v1"
COUNTERS = {"screened_target_selections", "accepted_nonzero_selections", "x_u_candidate_words_identical",
            "low_high_word_collisions", "endpoint_word_reconstruction_differences", "empty_rays"}


def require(condition, reason):
    if not condition:
        raise ValueError(f"nq-matched-dose-{reason}")


def is_sha(value):
    return type(value) is str and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def canonical(record):
    return json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii") + b"\n"


def fingerprint(record):
    return sha256(canonical(record)).hexdigest()


def bindings(protocol_sha256, role_sha256, helper_sha256):
    require(protocol_sha256 == PROTOCOL_SHA256 and is_sha(role_sha256) and is_sha(helper_sha256), "authority-pins")
    return {"protocol_sha256": protocol_sha256, "engineering_role_sha256": role_sha256,
            "dose_helper_sha256": helper_sha256, "crossed_result_sha256": PREDECESSOR_SHA256}


def band(width):
    require(type(width) is int and 2048 < width <= 8128, "source-width")
    return BANDS[0] if width <= 4096 else BANDS[1]


def verify_order(rows):
    require(type(rows) is list and len(rows) == 16, "engineering-article-roster")
    identities = []
    for ordinal, row in enumerate(rows):
        require(is_sha(row["id"]) and band(row["width"]) == BANDS[ordinal // 8], "engineering-width-or-identity-order")
        identities.append(row["id"])
    require(len(set(identities)) == 16, "duplicate-article")
    return tuple((row["id"], row["width"]) for row in rows)


def passed_by_band(rows, flags):
    return {key: sum(passed for row, passed in zip(rows, flags, strict=True) if band(row["width"]) == key) for key in BANDS}


def state_results(rows, field):
    return {state: sum(row[field][state] for row in rows) for state in STATES}


def positive_count(value, maximum):
    return type(value) is int and 0 <= value <= maximum


def checked_seed(seed, private, private_sha, safe, safe_sha, pins):
    require(is_sha(private_sha) and is_sha(safe_sha) and fingerprint(private) == private_sha
            and fingerprint(safe) == safe_sha, "seed-report-digest")
    shape = {"seed": seed, "pins": pins, "articles": 16, "articles_by_band": dict.fromkeys(BANDS, 8),
             "model_scored": False, "confirmation_role_opened": False, "issued_into_model": False}
    common = set(shape) | {"study", "roster_sha256", "within_state_minimum_diagnostic_ran"}
    safe_only = {"private_sha256", "feasible_articles", "feasible_by_band",
                 "articles_feasible_at_common_doses_by_state", "articles_feasible_at_within_state_doses_by_state",
                 "technical_counts", "first_failure_articles", "overlapping_failure_articles",
                 "overlapping_failed_ray_checks_by_axis", "represented_geometry"}
    require(set(private) == common | {"rows"} and set(safe) == common | safe_only
            and private["study"] == PRIVATE and safe["study"] == SAFE
            and all(private[key] == safe[key] == value for key, value in shape.items())
            and safe["private_sha256"] == private_sha, "seed-report-authority")
    rows = private["rows"]
    signature = verify_order(rows)
    require(private["roster_sha256"] == safe["roster_sha256"] == fingerprint(signature), "seed-roster-commitment")
    diagnostic = safe["within_state_minimum_diagnostic_ran"]
    require(type(diagnostic) is bool and private["within_state_minimum_diagnostic_ran"] == diagnostic,
            "seed-diagnostic-scope")
    first = Counter()
    for row in rows:
        require(set(row) == {"id", "width", "accepted", "first_failure", "at_common_doses_by_state",
                             "at_within_state_doses_by_state", "technical_counts"}
                and type(row["accepted"]) is bool, "private-row-shape")
        same = row["at_common_doses_by_state"]
        require(set(same) == set(STATES) and all(type(value) is bool for value in same.values())
                and row["accepted"] == all(same.values()), "row-common-state-gate")
        local = row["at_within_state_doses_by_state"]
        require((not diagnostic and local is None) or
                (diagnostic and set(local) == set(STATES) and all(type(value) is bool for value in local.values())),
                "row-within-state-diagnostic")
        failed = row["first_failure"]
        if row["accepted"]:
            require(failed is None, "accepted-row-failure")
        else:
            require(type(failed) is dict and set(failed) == {"state", "bank", "host", "direction", "dose", "reason"}
                    and failed["state"] in STATES and failed["bank"] in BANKS and failed["host"] in HOSTS
                    and failed["direction"] in DIRECTIONS and failed["dose"] in (*DOSES, "full", "both")
                    and type(failed["reason"]) is str and re.fullmatch(r"[a-z][a-z0-9_]{0,95}", failed["reason"]) is not None,
                    "row-failure-shape")
            first[failed["reason"]] += 1
        technical = row["technical_counts"]
        limits = dict.fromkeys(COUNTERS, SELECTIONS)
        limits.update(x_u_candidate_words_identical=32, low_high_word_collisions=32,
                      endpoint_word_reconstruction_differences=32, empty_rays=32)
        require(set(technical) == COUNTERS and all(positive_count(technical[key], limit) for key, limit in limits.items())
                and technical["accepted_nonzero_selections"] <= technical["screened_target_selections"],
                "row-technical-counts")
    flags = [row["accepted"] for row in rows]
    require(safe["feasible_articles"] == sum(flags) and safe["feasible_by_band"] == passed_by_band(rows, flags)
            and safe["first_failure_articles"] == dict(first)
            and safe["articles_feasible_at_common_doses_by_state"] == state_results(rows, "at_common_doses_by_state")
            and safe["articles_feasible_at_within_state_doses_by_state"] == (
                state_results(rows, "at_within_state_doses_by_state") if diagnostic else None)
            and safe["technical_counts"] == {name: sum(row["technical_counts"][name] for row in rows)
                                             for name in COUNTERS}, "seed-aggregate-rollup")
    return rows, signature


def reduce_seed_reports(reports, *, protocol_sha256, role_sha256, helper_sha256):
    """`reports` contains (seed, private dict, private pin, safe dict, safe pin), one per fit."""
    pins = bindings(protocol_sha256, role_sha256, helper_sha256)
    require(len(reports) == len(SEEDS) and {row[0] for row in reports} == set(SEEDS), "three-seed-roster")
    checks = {}
    signature = None
    for seed, private, private_sha, safe, safe_sha in sorted(reports):
        rows, signature_seed = checked_seed(seed, private, private_sha, safe, safe_sha, pins)
        if signature is None:
            signature = signature_seed
        require(signature == signature_seed, "cross-fit-order-and-width-signature")
        checks[seed] = rows, safe, private_sha, safe_sha
    rows = checks[SEEDS[0]][0]
    seeds_by_article = [sum(checks[s][0][i]["accepted"] for s in SEEDS) for i in range(len(rows))]
    joint = [count == len(SEEDS) for count in seeds_by_article]
    by_band = passed_by_band(rows, joint)
    common_by_state = {state: sum(all(checks[seed][0][i]["at_common_doses_by_state"][state] for seed in SEEDS)
                                  for i in range(len(rows))) for state in STATES}
    diagnostic = all(checks[seed][1]["within_state_minimum_diagnostic_ran"] for seed in SEEDS)
    statuses = {checks[seed][1]["within_state_minimum_diagnostic_ran"] for seed in SEEDS}
    require(len(statuses) == 1, "cross-fit-diagnostic-policy")
    local_by_state = {state: sum(all(checks[seed][0][i]["at_within_state_doses_by_state"][state] for seed in SEEDS)
                                 for i in range(len(rows))) for state in STATES} if diagnostic else None
    decision = sum(joint) >= 12 and all(value >= 6 for value in by_band.values())
    return {
        "study": POOLED, "pins": pins, "engineering_roster_sha256": fingerprint(signature),
        "article_denominator": 16, "article_denominator_by_band": dict.fromkeys(BANDS, 8),
        "required_joint_total": 12, "required_joint_per_band": 6, "joint_feasible_articles": sum(joint),
        "joint_feasible_by_band": by_band,
        "articles_by_number_of_passing_fits": {str(count): seeds_by_article.count(count) for count in range(4)},
        "joint_feasible_at_common_doses_by_state": common_by_state,
        "within_state_minimum_diagnostic_ran": diagnostic,
        "joint_feasible_at_within_state_doses_by_state": local_by_state,
        "fits": {str(seed): {"private_sha256": private_sha, "safe_sha256": safe_sha,
                             "feasible_articles": safe["feasible_articles"], "feasible_by_band": safe["feasible_by_band"],
                             "first_failure_articles": safe["first_failure_articles"]}
                 for seed, (_, safe, private_sha, safe_sha) in checks.items()},
        "technical_counts": {name: sum(safe["technical_counts"][name] for _, safe, _, _ in checks.values())
                             for name in sorted(COUNTERS)},
        "geometry_advance": decision, "model_scored": False, "confirmation_role_opened": False, "issued_into_model": False,
    }


def read_pinned(path, expected):
    path = Path(path)
    require(is_sha(expected) and path.is_absolute() and path.is_file() and path.resolve(strict=True) == path
            and 0 < path.stat().st_size <= 10_000_000, "input-artifact-path")
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == expected, "input-artifact-digest")
    return raw


def write_once(path, record):
    path = Path(path)
    require(path.is_absolute() and path.parent.resolve(strict=True) == path.parent
            and path.parent.stat().st_mode & 0o077 == 0, "private-output-directory")
    raw = canonical(record)
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600), "wb") as writer:
        writer.write(raw)
        writer.flush()
        os.fsync(writer.fileno())
    return sha256(raw).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--role-sha256", required=True)
    parser.add_argument("--helper-sha256", required=True)
    parser.add_argument("--report", nargs=5, action="append", required=True,
                        metavar=("SEED", "PRIVATE", "PRIVATE_SHA", "SAFE", "SAFE_SHA"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        bindings(args.protocol_sha256, args.role_sha256, args.helper_sha256)
        read_pinned(args.protocol, args.protocol_sha256)
        reports = []
        for seed, private, private_pin, safe, safe_pin in args.report:
            require(Path(private).stat().st_mode & 0o077 == 0, "private-input-permissions")
            reports.append((int(seed), json.loads(read_pinned(private, private_pin)), private_pin,
                            json.loads(read_pinned(safe, safe_pin)), safe_pin))
        result = reduce_seed_reports(reports, protocol_sha256=args.protocol_sha256, role_sha256=args.role_sha256,
                                     helper_sha256=args.helper_sha256)
        print(write_once(args.out, result))
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError) as exc:
        message = str(exc)
        raise SystemExit(message if re.fullmatch(r"nq-matched-dose-[a-z0-9-]+", message) else
                         "nq-matched-dose-owner-technical-stop") from None


if __name__ == "__main__":
    main()
