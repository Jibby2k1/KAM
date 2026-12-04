"""Owner-side strict Ohio engineering grade. Only aggregate counts may leave custody."""

import argparse
from collections import Counter
import hashlib
from itertools import permutations, product
import json
import math
import os
from pathlib import Path
import re
import stat
import struct
from dataclasses import dataclass


STUDY = "kam-census-ohio-tract-binding-engineering-v1"
RESULT_STUDY = "kam-census-ohio-engineering-stock-grade-v1"
ISSUANCE_STUDY = "kam-census-ohio-engineering-issuance-v1"
MODEL = "meta-llama/Meta-Llama-3-8B-Instruct"
MODEL_RECEIPT_SHA256 = "d05cf9e23791cef700188ca67c41c889cb94c69c038b00af1c8fe21de5b505ab"
NATIVE_HELPER_SHA256 = "5e00d599ebce5a02c0c017c7323ff08f1a320635f3079af80de0a204160550a4"
PROTOCOL_SHA256 = "0264d6b14b01ea2291465f62991078a91eac9603e8502025d37042906726d89a"
MODEL_IDENTITY = {
    "id": MODEL, "revision": "uf-hpg-2024-04-19", "receipt_sha256": MODEL_RECEIPT_SHA256,
    "tokenizer_sha256": "c05a3c2174e9edd5be19dc5a0748c42a9037bec2811ce062728bfd71f8702d78",
    "tokenizer_config_sha256": "f5ab4e87761aa98ebf26583956c4a1b74e2bbbff61ab13d5879e68106ff4dc94",
}
NATIVE_PRECISION = {
    "torch": "2.8.0+cu128", "cuda": "12.8", "gpu": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
    "float32_matmul_precision": "highest", "matmul_allow_tf32": False,
}
SOURCE_BINDINGS = {
    "state": "Ohio", "acquisition_sha256": "91fd308a0b648bb97255aaf4f1f976683c93b685dbacdf778d375f080ea16689",
    "capacity_sha256": "98fe38accbbb875d705fa4f4d2461269131e7a4a659f3d61fd9ac83492821319",
    "source_lock_sha256": "13d53828b7150e4a495fc125e332202c23131c8f2785417296c4659c294cf118",
}
TAPE_STUDY = "kam-census-ohio-blind-stock-worker-results-v1"
WORKER_STUDY = "kam-census-ohio-blind-stock-worker-safe-v1"
USER_HEADER, ASSISTANT_FOOTER = [128000, 128006, 882, 128007, 271], [128009, 128006, 78191, 128007, 271]
LETTERS = "ABC"
OPTIONS = (32, 33, 34)
VOCAB_SIZE = 128256
ASSIGNMENTS = ((0, 1, 2), (1, 2, 0), (2, 0, 1), (0, 2, 1), (1, 0, 2), (2, 1, 0))
ORDERS = tuple(permutations(range(3)))
FAMILIES, VIEWS = 24, 864
FOUR_POSITION_COUNTS = (6, 6, 6, 6)
PRIMARY_POLICY = "ohio-frozen-stock-70-75-v1"
PIN = re.compile(r"[0-9a-f]{64}\Z", re.ASCII)
JOB = re.compile(r"[1-9][0-9]*\Z", re.ASCII)
COUNTY = re.compile(r"39[0-9]{3}\Z", re.ASCII)
TRACT = re.compile(r"39[0-9]{9}\Z", re.ASCII)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def integer(value, lower, stop):
    return type(value) is int and lower <= value < stop


def matches(pattern, value):
    return type(value) is str and pattern.fullmatch(value) is not None


def shape(value, fields):
    return type(value) is dict and set(value) == set(fields.split())


def tally(values):
    values = tuple(values)
    return {"correct": sum(values), "total": len(values)}


def grade_row(row):
    """Use finite native BF16 words promoted faithfully to JSON binary64 floats."""
    require(shape(row, "id choice_logits top1_token_id") and matches(PIN, row["id"]),
            "worker row shape or handle drift")
    logits, top1 = row["choice_logits"], row["top1_token_id"]
    require(type(logits) is list and len(logits) == 3
            and all(type(score) is float and math.isfinite(score) for score in logits)
            and integer(top1, 0, VOCAB_SIZE), "invalid native score words or top token")
    for score in logits:
        try:
            word = struct.pack("<f", score)
        except OverflowError as error:
            raise ValueError("native option score overflows binary32") from error
        require(struct.unpack("<f", word)[0] == score and word[:2] == b"\0\0",
                "native score is not an exact promoted BF16 word")
    highest = max(logits)
    maxima = tuple(index for index, score in enumerate(logits) if score == highest)
    if top1 in OPTIONS:
        require(top1 == OPTIONS[maxima[0]], "unrestricted top token contradicts the native choice logits")
    return (maxima[0] if len(maxima) == 1 else None), (OPTIONS.index(top1) if top1 in OPTIONS else None)


def source_role(orientation):
    """Rebuild all source-derived labels independently of the saved orientation index."""
    require(shape(orientation, "study rows source_families") and orientation["study"] == STUDY
            and type(orientation["source_families"]) is list and len(orientation["source_families"]) == FAMILIES
            and type(orientation["rows"]) is list and len(orientation["rows"]) == VIEWS,
            "owner role envelope differs from the fixed Ohio source shape")
    roster, counties, geoids, logrecnos = {}, set(), set(), set()
    for item in orientation["source_families"]:
        require(shape(item, "family position county carrier_rows foil_row")
                and matches(PIN, item["family"]) and item["family"] not in roster
                and matches(COUNTY, item["county"]) and item["county"] not in counties
                and integer(item["position"], 0, 4)
                and type(item["carrier_rows"]) is list and len(item["carrier_rows"]) == 3,
                "owner family is duplicate or in the wrong Ohio namespace")
        family, county = item["family"], item["county"]
        counties.add(county)
        populations = []
        for row in (*item["carrier_rows"], item["foil_row"]):
            require(shape(row, "county code geoid logrecno header_population segment_population")
                    and row["county"] == county and matches(TRACT, row["code"])
                    and row["code"][:5] == county and row["code"] not in geoids
                    and row["geoid"] == "1400000US"+row["code"]
                    and integer(row["logrecno"], 1, 10**7) and row["logrecno"] not in logrecnos
                    and integer(row["header_population"], 1, 10**9)
                    and type(row["segment_population"]) is int
                    and row["header_population"] == row["segment_population"],
                    "owner source row lacks exact dual-population support or a unique typed identity")
            geoids.add(row["code"])
            logrecnos.add(row["logrecno"])
            populations.append(row["header_population"])
        require(len(set(populations)) == 4 and len({len(str(value)) for value in populations[:3]}) == 1,
                "three payloads and natural foil must be distinct, with matched payload width")
        roster[family] = item["position"], tuple(populations[:3])
    positions = Counter(p for p, _ in roster.values())
    require(list(roster) == sorted(roster) and tuple(positions[i] for i in range(4)) == FOUR_POSITION_COUNTS,
            "owner-family order or balanced position roster changed")

    by_id, cells = {}, set()
    for row in orientation["rows"]:
        require(shape(row, "id family position assignment_index menu_order answer_token_id")
                and matches(PIN, row["id"]) and row["id"] not in by_id
                and matches(PIN, row["family"]) and row["family"] in roster
                and integer(row["position"], 0, 4) and integer(row["assignment_index"], 0, 6)
                and type(row["menu_order"]) is list and len(row["menu_order"]) == 3
                and all(integer(index, 0, 3) for index in row["menu_order"])
                and len(set(row["menu_order"])) == 3, "owner view shape or identity drift")
        family, assignment, order = row["family"], row["assignment_index"], tuple(row["menu_order"])
        pos, payloads = roster[family]
        current = tuple(payloads[i] for i in ASSIGNMENTS[assignment])
        choices = tuple(payloads[i] for i in order)
        expected = choices.index(current[0])
        require(row["position"] == pos and type(row["answer_token_id"]) is int
                and row["answer_token_id"] == OPTIONS[expected] and (family, assignment, order) not in cells,
                "owner label disagrees with the exact typed lookup or repeats a grid cell")
        cells.add((family, assignment, order))
        by_id[row["id"]] = family, assignment, order, expected, pos
    require(cells == set(product(roster, range(6), ORDERS)), "incomplete exact 36-view grids")
    return by_id


def validate_wire(wire):
    require(shape(wire, "study rows") and wire["study"] == STUDY and type(wire["rows"]) is list
            and len(wire["rows"]) == VIEWS, "native wire shape differs")
    seen, prompts, widths = set(), set(), []
    for row in wire["rows"]:
        require(shape(row, "id input_ids") and matches(PIN, row["id"]) and row["id"] not in seen
                and type(row["input_ids"]) is list and 10 < len(row["input_ids"]) <= 160
                and all(integer(token, 0, VOCAB_SIZE) for token in row["input_ids"])
                and row["input_ids"][:5] == USER_HEADER and row["input_ids"][-5:] == ASSISTANT_FOOTER
                and all(token < USER_HEADER[0] for token in row["input_ids"][5:-5]),
                "native wire shape, width or owner-blind ID drift")
        words = tuple(row["input_ids"])
        require(words not in prompts, "two sealed Ohio rows contain the same exact prompt")
        prompts.add(words)
        seen.add(row["id"])
        widths.append(len(row["input_ids"]))
    return tuple(row["id"] for row in wire["rows"]), tuple(widths)


@dataclass(frozen=True)
class Cell:
    gold: int
    choice: int | None
    top1: int | None
    position: int

    @property
    def strict(self):
        return self.choice == self.gold

    @property
    def token(self):
        return self.top1 == self.gold

    @property
    def joint(self):
        return self.strict and self.token


def reports(rows):
    rows = tuple(rows)
    constrained = Counter(LETTERS[row.choice] if row.choice is not None else "tie" for row in rows)
    tokens = Counter(LETTERS[row.top1] if row.top1 is not None else "other" for row in rows)
    return {"strict_choice": tally(row.strict for row in rows),
            "unrestricted_correct_token": tally(row.token for row in rows),
            "unrestricted_correct_with_strict_choice": tally(row.joint for row in rows),
            "choice_counts": {key: constrained[key] for key in (*LETTERS, "tie")},
            "unrestricted_token_counts": {key: tokens[key] for key in (*LETTERS, "other")}}


def engineering_decision(strict, assignments, target_payloads, joint, letter_by_orbit):
    require(len(assignments) == 6 and len(target_payloads) == 3 and len(letter_by_orbit) == 6
            and all(integer(x, 0, 25) for x in (strict, *assignments, *target_payloads))
            and integer(joint, 0, 865) and all(integer(x, 0, 145) for x in letter_by_orbit),
            "engineering decision requires all fixed denominators")
    checks = {"all_36_strict_families": strict >= 17,
              "every_assignment_strict_all_orders": all(count >= 17 for count in assignments),
              "every_payload_strict_both_orbits_all_orders": all(count >= 17 for count in target_payloads),
              "all_view_joint_unrestricted": joint >= 648,
              "each_letter_by_orbit_strict_choice": all(count >= 94 for count in letter_by_orbit)}
    return {"policy": PRIMARY_POLICY,
            "minimum_counts": {"all_36_strict_families": {"correct": 17, "total": 24},
                               "every_assignment_strict_all_orders": {"correct": 17, "total": 24},
                               "every_payload_strict_both_orbits_all_orders": {"correct": 17, "total": 24},
                               "all_view_joint_unrestricted": {"correct": 648, "total": 864},
                               "each_letter_by_orbit_strict_choice": {"correct": 94, "total": 144}},
            "checks": checks, "all_passed": all(checks.values()),
            "authorizes_texas_or_intervention": False}


def grade(orientation, records, *, wire_ids):
    """Pure grader for authenticated owner and worker payloads. Never return row-level details."""
    reference = source_role(orientation)
    require(tuple(reference) == tuple(wire_ids) and type(records) is list and len(records) == VIEWS,
            "sealed key, wire and worker rosters disagree")
    cells = {}
    for identity, row in zip(wire_ids, records, strict=True):
        choice, token = grade_row(row)
        require(identity == row["id"], "worker output order differs from sealed wire")
        family, assignment, order, gold, position = reference[identity]
        cells[family, assignment, order] = Cell(gold, choice, token, position)
    families = tuple(sorted({family for family, _, _ in cells}))

    def select(assignments, orders, pick=families):
        return (cells[key] for key in product(pick, assignments, orders))

    def strict_families(assignments, orders, *, joint=False):
        return tally(all(cell.joint if joint else cell.strict for cell in select(assignments, orders, (family,)))
                     for family in families)

    all_assignments = tuple(range(6))
    strict = strict_families(all_assignments, ORDERS)
    joint_strict = strict_families(all_assignments, ORDERS, joint=True)
    assignment_counts = [strict_families((assignment,), ORDERS) for assignment in all_assignments]
    payload_counts = [strict_families((payload, payload+3), ORDERS) for payload in range(3)]

    orbits, label_checks = {}, []
    for name, orbit in (("even", (0, 1, 2)), ("odd", (3, 4, 5))):
        letter = {label: reports(row for row in select(orbit, ORDERS) if row.gold == index)
                  for index, label in enumerate(LETTERS)}
        label_checks.extend(item["strict_choice"]["correct"] for item in letter.values())
        require(all(item["strict_choice"]["total"] == 144 for item in letter.values()),
                "letter-by-orbit denominator drift")
        orbits[name] = {"views": reports(select(orbit, ORDERS)),
                        "strict_all_18_families": strict_families(orbit, ORDERS),
                        "strict_all_3_assignments_by_order": [strict_families(orbit, (order,)) for order in ORDERS],
                        "by_gold_letter": letter}
    all_views = reports(cells.values())
    assigned = tuple(range(1, 6))
    positions = {position: tuple(family for family in families
                                 if cells[family, 0, ORDERS[0]].position == position)
                 for position in range(4)}
    assignment_summary = [
        {"assignment": index, "factual": index == 0, "strict_all_6_families": assignment_counts[index],
         "views": reports(select((index,), ORDERS))}
        for index in all_assignments
    ]
    pairs = [(cells[family, payload, order], cells[family, payload+3, order])
             for family, payload, order in product(families, range(3), ORDERS)]
    return {
        "source_validity": {"typed_distinct_county_families": len(families), "source_valid_choices": len(cells),
                            "native_factual_views": 144, "controlled_assigned_views": 720,
                            "foil_never_in_answer_menu_views": len(cells),
                            "target_position_family_counts": [len(positions[pos]) for pos in range(4)]},
        "model": {"views": all_views, "strict_all_36_families": strict,
                  "strict_all_36_families_joint_unrestricted": joint_strict,
                  "assignment_orbits": orbits, "per_assignment": assignment_summary,
                  "strict_both_orbits_all_12_by_target_payload": payload_counts,
                  "by_option_order": [{"menu_order": list(order), "views": reports(select(all_assignments, (order,))),
                                       "strict_all_6_assignments": strict_families(all_assignments, (order,))}
                                      for order in ORDERS],
                  "by_target_position": [reports(select(all_assignments, ORDERS, positions[pos]))
                                         for pos in range(4)],
                  "factual": {"views": reports(select((0,), ORDERS)), "strict_all_6_families": assignment_counts[0]},
                  "assigned": {"views": reports(select(assigned, ORDERS)),
                               "strict_all_30_families": strict_families(assigned, ORDERS)},
                  "same_target_different_other_carriers": {
                      "identical_unique_constrained_choice": tally(a.choice is not None and a.choice == b.choice
                                                                   for a, b in pairs),
                      "both_strict_correct": tally(a.strict and b.strict for a, b in pairs),
                      "both_joint_correct": tally(a.joint and b.joint for a, b in pairs)}},
        "nonmodel_controls": {
            "fixed_letter_guesses": {letter: tally(cell.gold == index for cell in cells.values())
                                      for index, letter in enumerate(LETTERS)},
            "fixed_printed_row_guesses": [{"views": tally(cell.position == pos for cell in cells.values()),
                                          "strict_all_36_families": {"correct": len(positions[pos]), "total": FAMILIES}}
                                         for pos in range(4)],
            "always_lookup_publisher_factual_value": {
                "all_views": tally(cell.gold == order.index(0) for (_, _, order), cell in cells.items()),
                "assigned_only": tally(cell.gold == order.index(0)
                                       for (_, assignment, order), cell in cells.items() if assignment != 0),
                "strict_all_36_families": {"correct": 0, "total": FAMILIES}},
            "association_blind_choice_ceiling_at_fixed_order": {"correct": 2, "total": 6},
            "association_blind_can_pass_all_3_assignments_in_an_orbit": False,
        },
        "engineering_reference": engineering_decision(strict["correct"], [x["correct"] for x in assignment_counts],
                                                       [x["correct"] for x in payload_counts],
                                                       all_views["unrestricted_correct_with_strict_choice"]["correct"],
                                                       label_checks),
    }


def owner_directory(path):
    meta = path.lstat()
    require(stat.S_ISDIR(meta.st_mode) and meta.st_uid == os.geteuid()
            and stat.S_IMODE(meta.st_mode) in (0o700, 0o2700), "unprotected owner directory")


def unique_fields(pairs):
    value = dict(pairs)
    require(len(value) == len(pairs), "duplicate field in authenticated JSON")
    return value


def signed_json(path, digest, max_bytes):
    require(matches(PIN, digest), "missing independent SHA-256")
    owner_directory(path.parent)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as source:
        meta = os.fstat(source.fileno())
        require(stat.S_ISREG(meta.st_mode) and meta.st_uid == os.geteuid()
                and stat.S_IMODE(meta.st_mode) == 0o600 and 0 < meta.st_size <= max_bytes,
                "unauthenticated owner file mode or size")
        data = source.read(max_bytes+1)
    require(len(data) == meta.st_size and hashlib.sha256(data).hexdigest() == digest,
            "owner bytes differ from their independent commitment")
    return json.loads(data, object_pairs_hook=unique_fields)


def authenticate_issuance(issuance, role_protocol):
    require(shape(issuance, "study job_id stage_sha256 protocol_sha256 history_authority_sha256 scope "
                  "source_projection geometry canary candidate_limit max_prompt_tokens model_run texas_role_issued "
                  "held_role_issued geometry_pass view_count artifacts any_individual_records_exported")
            and issuance["study"] == ISSUANCE_STUDY and issuance["scope"] == "Ohio engineering only"
            and issuance["protocol_sha256"] == role_protocol
            and matches(JOB, issuance["job_id"]) and matches(PIN, issuance["stage_sha256"])
            and matches(PIN, issuance["history_authority_sha256"])
            and issuance["candidate_limit"] == 8 and issuance["max_prompt_tokens"] == 160
            and issuance["geometry_pass"] is True and issuance["view_count"] == VIEWS
            and all(issuance[key] is False for key in ("model_run", "texas_role_issued", "held_role_issued",
                                                       "any_individual_records_exported")),
            "issuance differs from the sealed 24-family Ohio role")
    source, geometry, artifacts = (issuance[key] for key in ("source_projection", "geometry", "artifacts"))
    require(type(source) is dict and all(source.get(key) == val for key, val in SOURCE_BINDINGS.items())
            and source.get("protocol_sha256") == role_protocol and source.get("texas_record_members_opened") is False
            and source.get("model_run") is False and type(geometry) is dict and geometry.get("state") == "Ohio"
            and geometry.get("source_passed") is True and geometry.get("model_executed") is False
            and geometry.get("selected_families") == geometry.get("required") == FAMILIES
            and geometry.get("matched_position_counts") == list(FOUR_POSITION_COUNTS)
            and geometry.get("option_ids") == list(OPTIONS)
            and shape(artifacts, "worker_wire_sha256 worker_geometry_sha256 owner_label_sha256")
            and all(matches(PIN, digest) for digest in artifacts.values()), "source or role custody lineage differs")
    return artifacts


def expected_worker(args, wire_pin, widths):
    return {
        "phase": "blind_stock", "protocol_sha256": args.stock_protocol_sha256,
        "stage_sha256": args.worker_stage_sha256, "issuance_sha256": args.issuance_sha256,
        "wire_sha256": wire_pin, "native_helper_sha256": args.native_helper_sha256, "job_id": args.job,
        "model": MODEL_IDENTITY, "native_precision": NATIVE_PRECISION, "families": FAMILIES, "views": VIEWS,
        "canary_widths": [min(widths), max(widths)], "canary_full_vocabulary_fp32_exact": True,
        "canary_compared_words": 2*VOCAB_SIZE, "native_batch_size": 1, "native_sdpa_uncached": True,
        "native_flash_only": True, "option_token_ids": list(OPTIONS), "owner_orientation_opened": False,
    }


def same_values(actual, expected):
    """Exclude JSON boolean/int substitutions anywhere in a pinned native header."""
    return json.dumps(actual, sort_keys=True, separators=(",", ":"), allow_nan=False) == json.dumps(
        expected, sort_keys=True, separators=(",", ":"), allow_nan=False)


def admit_worker(args, wire_pin, identifiers, widths):
    owner_directory(args.stock_dir)
    safe = signed_json(args.stock_dir / "stock-worker.safe.json", args.worker_receipt_sha256, 16_384)
    expected = expected_worker(args, wire_pin, widths)
    require(type(safe) is dict and set(safe) == {"study", "score_tape_sha256", *expected}
            and safe["study"] == WORKER_STUDY and matches(PIN, safe["score_tape_sha256"])
            and same_values({key: safe[key] for key in expected}, expected),
            "exact native worker receipt, controls or scheduler identity differs")
    tape = signed_json(args.stock_dir / "stock-scores.private.json", safe["score_tape_sha256"], 1_048_576)
    require(type(tape) is dict and set(tape) == {"study", "records", *expected}
            and tape["study"] == TAPE_STUDY and same_values({key: tape[key] for key in expected}, expected)
            and type(tape["records"]) is list and len(tape["records"]) == VIEWS,
            "private score tape failed worker-envelope parity")
    for identity, row in zip(identifiers, tape["records"], strict=True):
        grade_row(row)
        require(row["id"] == identity, "sealed worker order differs from its opaque wire")
    return tape["records"], safe["score_tape_sha256"]


def run(args):
    require(matches(JOB, args.job) and all(matches(PIN, getattr(args, name+"_sha256")) for name in (
        "issuance", "worker_receipt", "worker_stage", "role_protocol", "stock_protocol", "native_helper")),
        "invalid external grade authority")
    require(args.native_helper_sha256 == NATIVE_HELPER_SHA256, "wrong fixed native reader helper")
    require(args.role_protocol_sha256 == args.stock_protocol_sha256 == PROTOCOL_SHA256,
            "role and stock decisions differ from the frozen protocol")
    owner_directory(args.role_dir)
    owner_directory(args.out.parent)
    require(not os.path.lexists(args.out), "aggregate grade path already exists")
    issuance = signed_json(args.role_dir / "issuance.safe.json", args.issuance_sha256, 131_072)
    pins = authenticate_issuance(issuance, args.role_protocol_sha256)
    wire = signed_json(args.role_dir / "worker" / "wire.private.json", pins["worker_wire_sha256"], 4_194_304)
    identifiers, widths = validate_wire(wire)
    records, tape_sha = admit_worker(args, pins["worker_wire_sha256"], identifiers, widths)
    orientation = signed_json(args.role_dir / "owner" / "orientation.private.json", pins["owner_label_sha256"],
                              1_048_576)
    result = grade(orientation, records, wire_ids=identifiers)
    result.update({"study": RESULT_STUDY, "scope": "Ohio frozen engineering only", "job_id": args.job,
                   "model_identity": MODEL_IDENTITY, "native_precision": NATIVE_PRECISION,
                   "source_issuance_sha256": args.issuance_sha256, "stock_protocol_sha256": args.stock_protocol_sha256,
                   "role_protocol_sha256": args.role_protocol_sha256, "worker_stage_sha256": args.worker_stage_sha256,
                   "worker_receipt_sha256": args.worker_receipt_sha256, "worker_tape_sha256": tape_sha,
                   "grade_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   "source_validity_checks_passed": True, "technical_checks_passed": True,
                   "texas_role_opened": False, "individual_records_exported": False})
    data = (json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("ascii")
    fd = os.open(args.out, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    return hashlib.sha256(data).hexdigest()


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("role-dir", "stock-dir", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    for name in ("issuance-sha256", "worker-receipt-sha256", "worker-stage-sha256", "role-protocol-sha256",
                 "stock-protocol-sha256", "native-helper-sha256", "job"):
        parser.add_argument(f"--{name}", required=True)
    args = parser.parse_args()
    try:
        digest = run(args)
    except (OSError, ValueError, TypeError, KeyError, OverflowError, IndexError) as error:
        raise SystemExit(f"Ohio engineering grade stopped before release ({type(error).__name__}).") from None
    print(digest, args.out.name)


if __name__ == "__main__":
    main()
