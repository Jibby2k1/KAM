"""Offline diagnostics for a pinned E317 Census Places ZIP, with no HTTP entry point."""

from collections import Counter
import csv
from dataclasses import dataclass
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import re
import sys

# Read-only reuse of the immutable v1 transport/schema constants and ZIP decoder.
# This module deliberately does not construct or call the v1 transport.
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "v1-reference"))
from phase_f_e317 import PhaseFStop, canonical, member_bytes, official_plan  # noqa: E402


TELEMETRY = "E317-F-recovery-v2-counts"
PUBLIC_PREDICATES = (
    "field_count_not_12",
    "usps_not_two_uppercase_ascii_letters",
    "geoid_not_seven_ascii_digits",
    "geoid_is_two_digit_state_shape",
    "geoid_is_five_digit_county_shape",
    "geoid_is_ten_digit_county_subdivision_shape",
    "geoid_repeated_after_first_structurally_projectable_row",
    "name_blank_after_registered_trailing_trim",
    "lsad_not_two_ascii_decimal_digits_v1",
    "lsad_blank_after_registered_trailing_trim",
    "lsad_is_one_ascii_decimal_digit",
    "lsad_is_two_ascii_alphanumeric_characters_with_a_letter",
    "lsad_token_without_registered_noncohort_authority_v2",
    "would_fail_v1_combined_identity_flags",
)
ROW_FATAL = (
    "field_count_not_12",
    "usps_not_two_uppercase_ascii_letters",
    "geoid_not_seven_ascii_digits",
    "geoid_repeated_after_first_structurally_projectable_row",
    "name_blank_after_registered_trailing_trim",
    "lsad_token_without_registered_noncohort_authority_v2",
)
COHORT_BUCKETS = ("outside_registered_states", "development", "confirmation", "unresolved_usps_syntax")
TYPES = ("registered_numeric", "other_two_decimal_digits", "documented_out_of_target_exception", "unresolved")
ASCII_LSAD_AUTHORITY_SHAPE = re.compile(r"(?:[0-9]|[0-9A-Z]{2})\Z")
COMBINED_FLAGS = (
    "usps_not_two_uppercase_ascii_letters", "geoid_not_seven_ascii_digits",
    "geoid_repeated_after_first_structurally_projectable_row", "name_blank_after_registered_trailing_trim",
    "lsad_not_two_ascii_decimal_digits_v1",
)


@dataclass(frozen=True)
class Inspection:
    safe: dict
    projected: tuple


def require(condition, code):
    if not condition:
        raise PhaseFStop("source", code)


def authority_tokens(noncohort_tokens, frame):
    """Only explicitly authorized literal LSAD exceptions can enter the projection."""
    result = frozenset(noncohort_tokens)
    require(all(isinstance(token, str) and ASCII_LSAD_AUTHORITY_SHAPE.fullmatch(token)
                and not re.fullmatch(r"[0-9]{2}", token) and token not in frame["legal_suffix_by_lsad"]
                for token in result), "invalid_noncohort_lsad_authority")
    return result


def physical_rows(text, variant):
    if variant == "csv":
        return csv.reader(StringIO(text, newline=""), delimiter="\t", quoting=csv.QUOTE_NONE, strict=True)
    lines = re.split(r"\r\n|\n|\r", text)
    if lines and lines[-1] == "":
        lines.pop()
    return (line.split("\t") for line in lines)


def row_flags(state, geoid, label, lsad, seen, approved):
    flags = set()
    if not re.fullmatch(r"[A-Z]{2}", state):
        flags.add("usps_not_two_uppercase_ascii_letters")
    if not re.fullmatch(r"[0-9]{7}", geoid):
        flags.add("geoid_not_seven_ascii_digits")
        namespaces = {2: "geoid_is_two_digit_state_shape", 5: "geoid_is_five_digit_county_shape",
                      10: "geoid_is_ten_digit_county_subdivision_shape"}
        if len(geoid) in namespaces and re.fullmatch(r"[0-9]+", geoid):
            flags.add(namespaces[len(geoid)])
    elif geoid in seen:
        flags.add("geoid_repeated_after_first_structurally_projectable_row")
    else:
        seen.add(geoid)
    if not label:
        flags.add("name_blank_after_registered_trailing_trim")
    if not re.fullmatch(r"[0-9]{2}", lsad):
        flags.add("lsad_not_two_ascii_decimal_digits_v1")
        if not lsad:
            flags.add("lsad_blank_after_registered_trailing_trim")
        if re.fullmatch(r"[0-9]", lsad):
            flags.add("lsad_is_one_ascii_decimal_digit")
        if re.fullmatch(r"[A-Z0-9]{2}", lsad):
            flags.add("lsad_is_two_ascii_alphanumeric_characters_with_a_letter")
        if lsad not in approved:
            flags.add("lsad_token_without_registered_noncohort_authority_v2")
    if any(flag in flags for flag in COMBINED_FLAGS):
        flags.add("would_fail_v1_combined_identity_flags")
    return flags


def lsad_bucket(lsad, frame, approved):
    if lsad in frame["legal_suffix_by_lsad"]:
        return "registered_numeric"
    if re.fullmatch(r"[0-9]{2}", lsad):
        return "other_two_decimal_digits"
    if lsad in approved:
        return "documented_out_of_target_exception"
    return "unresolved"


def classify_counts(row, assigned_role, frame, approved, classifications, flags):
    state, _, _, lsad = row
    role = ("unresolved_usps_syntax" if "usps_not_two_uppercase_ascii_letters" in flags
            else assigned_role.get(state, "outside_registered_states"))
    kind = lsad_bucket(lsad, frame, approved)
    classifications[(role, kind)] += 1


def inspect_member(data, frame, *, variant, documented_noncohort_lsad=()):
    approved = authority_tokens(documented_noncohort_lsad, frame)
    measure = Counter()
    classifications = Counter()
    projected = []
    try:
        text = data.decode("utf-8-sig", errors="strict")
    except UnicodeDecodeError:
        raise PhaseFStop("source", "strict_utf8_schema_failed") from None
    expected = frame["required_header_in_order"]
    assigned_role = {state: role for role, states in frame["roles"].items() for state in states}
    records = physical_rows(text, variant)
    header = next(records, ())
    require([part.rstrip() for part in header] == expected, "gazetteer_header_mismatch")
    seen = set()
    count = 0
    fatal_rows = 0
    for raw in records:
        count += 1
        if len(raw) != len(expected):
            measure["field_count_not_12"] += 1
            fatal_rows += 1
            continue
        fields = [part.rstrip() for part in raw]
        if variant == "csv":
            lookup = dict(zip(expected, fields))
            row = tuple(lookup[key] for key in frame["project_only"])
        else:
            row = (fields[0], fields[1], fields[3], fields[4])
        flags = row_flags(*row, seen, approved)
        measure.update(flags)
        classify_counts(row, assigned_role, frame, approved, classifications, flags)
        if flags.intersection(ROW_FATAL):
            fatal_rows += 1
        else:
            projected.append(row)
    require(count > 0, "gazetteer_rows_absent")
    safe = {
        "canonical_telemetry_version": TELEMETRY,
        "physical_data_rows": count,
        "fully_projectable_rows": len(projected),
        "fatal_rows": fatal_rows,
        "predicate_counts_nonexclusive": {flag: measure[flag] for flag in PUBLIC_PREDICATES},
        "structurally_wide_row_type_counts": {role: {kind: classifications[(role, kind)] for kind in TYPES}
                                             for role in COHORT_BUCKETS},
        "geography_rows_emitted": 0,
        "invalid_row_values_emitted": 0,
    }
    require(count == len(projected) + fatal_rows, "telemetry_row_count_inconsistent")
    return Inspection(safe, tuple(projected))


def inspect_twice(member, frame, *, documented_noncohort_lsad=()):
    left = inspect_member(member, frame, variant="manual", documented_noncohort_lsad=documented_noncohort_lsad)
    right = inspect_member(member, frame, variant="csv", documented_noncohort_lsad=documented_noncohort_lsad)
    require(left == right, "independent_projection_or_telemetry_disagrees")
    return left


def diagnose_zip(path, config):
    # The offline CLI has an empty exception registry. A publisher-documented
    # literal exception requires a separately sealed roster admission change.
    cap = config["caps"]["census_file_max_encoded_bytes"]
    with path.open("rb") as source:
        compressed = source.read(cap + 1)
    require(0 < len(compressed) <= cap, "offline_zip_size_outside_cap")
    seal = {"canonical_telemetry_version": TELEMETRY, "kind": "one_local_zip_diagnostic",
            "roster_admitted": False, "native_requests_performed_by_this_program": 0,
            "zip_encoded_bytes": len(compressed), "zip_sha256": sha256(compressed).hexdigest(),
            "member_decoded_bytes": None, "member_sha256": None, "independent_parsers_agree": None}
    try:
        member = member_bytes(compressed, config["frame"], config["caps"]["census_member_max_decoded_bytes"])
        seal.update(member_decoded_bytes=len(member), member_sha256=sha256(member).hexdigest())
        checked = inspect_twice(member, config["frame"])
        seal.update(checked.safe, independent_parsers_agree=True)
        seal["status"] = "row_predicate_stop" if checked.safe["fatal_rows"] else "diagnostic_parsers_agree"
    except PhaseFStop as error:
        seal.update(status="source_stop", stop_code=error.code)
    except csv.Error:
        seal.update(status="source_stop", stop_code="independent_csv_structure_error")
    return seal


def main():
    from argparse import ArgumentParser
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("owner_local_zip", type=Path)
    args = cli.parse_args()
    try:
        result = diagnose_zip(args.owner_local_zip, official_plan())
    except PhaseFStop as error:
        raise SystemExit(f"Offline Phase F stop ({error.code})") from None
    sys.stdout.buffer.write(canonical(result) + b"\n")
    if result["status"] != "diagnostic_parsers_agree":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
