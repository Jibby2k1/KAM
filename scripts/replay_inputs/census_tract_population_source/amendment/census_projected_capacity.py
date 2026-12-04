"""Replay the sealed Census capacity parser using only accessed ASCII fields."""

from argparse import ArgumentParser
from pathlib import Path
import os
import re
from unittest.mock import patch
from zipfile import BadZipFile
from zlib import error as DeflateError

import census_capacity as original
import zip_metadata


ROOT = Path(__file__).resolve().parent
STUDY = "kam-census-pl2020-source-field-projection-amendment-v1"
AMENDMENT_SHA256 = "75de77102320308f25df9f24c2b54c37914703022d5721c0045191555095efb7"
ORIGINAL_CODE_SHA256 = "d8b2affbbfc5c6da2c46b32f563641500007a98822629f9fb05eb05245e3d049"
ORIGINAL_RANGE_CODE_SHA256 = "05a171f2f6126a535c4c5a13ddc3747e4302e26d3c2b9e5a6c47f9dcb733b27f"
ORIGINAL_PROSPECT_SHA256 = "8ce33f264e5be3cc82875920b72448670e186e233875f60eef57586833cacbf6"
ORIGINAL_LOCK_SHA256 = "13d53828b7150e4a495fc125e332202c23131c8f2785417296c4659c294cf118"

# Valid UTF-8 scalar encodings. The restricted edge continuations rule out
# overlong representations, UTF-16 surrogates, and values after U+10FFFF.
UTF8_BYTES = re.compile(
    rb"(?:[\x00-\x7f]|[\xc2-\xdf][\x80-\xbf]|\xe0[\xa0-\xbf][\x80-\xbf]|"
    rb"[\xe1-\xec\xee-\xef][\x80-\xbf]{2}|\xed[\x80-\x9f][\x80-\xbf]|"
    rb"\xf0[\x90-\xbf][\x80-\xbf]{2}|[\xf1-\xf3][\x80-\xbf]{3}|\xf4[\x80-\x8f][\x80-\xbf]{2})*"
)


class UsedFieldError(ValueError):
    """Selected word outside its ASCII storage contract. Carries no record values."""


class ProjectedRow:
    __slots__ = ("_words",)

    def __init__(self, words):
        self._words = words

    def __getitem__(self, index):
        try:
            return self._words[index].decode("ascii", "strict")
        except UnicodeDecodeError:
            raise UsedFieldError("non_ascii_analytically_used_field") from None


def _utf8_valid(words):
    return words.isascii() or UTF8_BYTES.fullmatch(words) is not None


def projected_records(stream, width, expected_bytes, delimiter, audit):
    """View records without converting unused fields or changing their bytes."""
    original.require(delimiter == "|", "registered_literal_pipe_required")
    seen = 0
    for raw in iter(lambda: stream.readline(original.MAX_LINE + 1), b""):
        seen += len(raw)
        original.require(len(raw) <= original.MAX_LINE and seen <= expected_bytes, "record_size_or_expanded_bound")
        body = raw.removesuffix(b"\n").removesuffix(b"\r")
        fields = body.split(b"|")
        original.require(len(fields) == width, "publisher_record_width")
        yield ProjectedRow(fields)
        # The original counter has now performed strict ASCII access to every
        # relevant field for this row. ASCII pipes cannot split a valid UTF-8 sequence.
        audit["publisher_rows"] += 1
        audit["rows_with_invalid_utf8_in_excluded_fields"] += not _utf8_valid(body)
    original.require(seen == expected_bytes, "member_expanded_size_drift")


def empty_audit():
    return {"publisher_rows": 0, "rows_with_invalid_utf8_in_excluded_fields": 0}


def _bindings():
    files = ((ROOT / "AMENDMENT.md", AMENDMENT_SHA256), (Path(original.__file__), ORIGINAL_CODE_SHA256),
             (Path(zip_metadata.__file__), ORIGINAL_RANGE_CODE_SHA256),
             (original.ROOT / "PROSPECT.md", ORIGINAL_PROSPECT_SHA256))
    original.require(all(original.digest(path.read_bytes()) == expected for path, expected in files)
                     and original.LOCK_SHA256 == ORIGINAL_LOCK_SHA256, "projection_amendment_ancestor_drift")
    return original._lock(original.ROOT / "SOURCE_LOCK.json")


def run(archive_dir, acquisition, owner_pin):
    lock = _bindings()
    states = lock["states"]
    members = {name: (state, role) for state, authority in states.items()
               for role, name in authority["opened_members"].items()}
    original.require(len(members) == 2 * len(states), "projection_member_authority")
    tallies = {state: {} for state in states}

    def reader(stream, width, expected_bytes, delimiter):
        original.require(stream.name in members, "projection_member_not_allowed")
        state, role = members[stream.name]
        original.require(role not in tallies[state], "projection_member_reopened")
        audit = tallies[state][role] = empty_audit()
        return projected_records(stream, width, expected_bytes, delimiter, audit)

    # Only the record access changes. The sealed original still owns the full
    # authentication, member selection, joins, semantic checks and count formula.
    with patch.object(original, "records", reader):
        old_result = original.run(archive_dir, acquisition, owner_pin)
    for state, counts in tallies.items():
        original.require(set(counts) == set(states[state]["opened_members"])
                         and all(audit["publisher_rows"] == old_result["state_capacities"][state]["joined_publisher_records"]
                                 and 0 <= audit["rows_with_invalid_utf8_in_excluded_fields"] <= audit["publisher_rows"]
                                 for audit in counts.values()), "projection_row_audit_does_not_reconcile")
    return {**old_result, "projection_amendment": {"study": STUDY, "protocol_sha256": AMENDMENT_SHA256,
            "original_census_sha256": ORIGINAL_CODE_SHA256, "original_range_code_sha256": ORIGINAL_RANGE_CODE_SHA256,
            "original_protocol_sha256": ORIGINAL_PROSPECT_SHA256, "original_acquisition_job": "54242836",
            "original_stopped_census_job": "54242989", "members_by_state": tallies,
            "all_analytically_used_fields_ascii": True, "source_bytes_replaced": False}}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--archive-dir", type=Path, required=True)
    parser.add_argument("--acquisition", type=Path, required=True)
    parser.add_argument("--acquisition-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        original.require(not os.path.lexists(args.output), "immutable_aggregate_path_required")
        original._owner_dir(args.output.parent)
        value = run(args.archive_dir, args.acquisition, args.acquisition_sha256)
        print(original._publish(args.output, value))
    except UsedFieldError:
        raise SystemExit("Census projected capacity stopped (non-ASCII in an analytically used field)") from None
    except (OSError, KeyError, TypeError, UnicodeError, ValueError, BadZipFile, DeflateError):
        raise SystemExit("Census projected capacity stopped (source authority, record structure, or owner I/O)") from None


if __name__ == "__main__":
    main()
