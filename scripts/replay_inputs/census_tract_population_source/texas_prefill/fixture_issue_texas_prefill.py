"""Synthetic ZIP projection and generated Texas enrollment; no real Census rows."""

from argparse import ArgumentParser
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

from fixture_census_capacity import mock_data
from zip_metadata import EOCD, parse_central, parse_tail
import issue_texas_prefill as issue


ROOT = Path(__file__).parent
KEY = bytes(reversed(range(32)))


def texas_generated_archive(source):
    original, amended = source.load_ancestors()
    lock = amended._bindings()
    schema = lock["schema"]
    geo, segment = mock_data(schema)
    gi, si = (schema[name]["indices_zero_based"] for name in ("geo_header", "segment_01"))
    for row in geo:
        row[gi["STUSAB"]] = "TX"
        row[gi["STATE"]] = "48"
        row[gi["GEOCODE"]] = "48" + row[gi["GEOCODE"]][2:]
        row[gi["GEOID"]] = row[gi["GEOID"]][:9] + "48" + row[gi["GEOID"]][11:]
    for row in segment:
        row[si["STUSAB"]] = "TX"
    geo[3][87] = b"unused\xff"
    authority = lock["states"]["Texas"] | {"county_metadata_ceiling": 3, "required_foil_county_families": 1}

    def pack(rows):
        return b"".join(b"|".join(word if isinstance(word, bytes) else word.encode() for word in row) + b"\r\n"
                        for row in rows)

    def fixture_zip(seg):
        buf = BytesIO()
        with ZipFile(buf, "w", compression=ZIP_DEFLATED) as z:
            z.writestr(issue.MEMBERS["segment_01"], pack(seg))
            z.writestr("tx000022020.pl", b"do not decode any nonregistered member")
            z.writestr(issue.MEMBERS["geo_header"], pack(geo))
        payload = buf.getvalue()
        count, at, size = parse_tail(payload[-EOCD.size:], len(payload))
        inventory = authority | {"members": parse_central(payload[at:at+size], count, at)}
        return BytesIO(payload), inventory

    member_names = []
    original_open = ZipFile.open

    def open_checked(self, name, *args, **kwargs):
        member_names.append(name.filename if hasattr(name, "filename") else name)
        return original_open(self, name, *args, **kwargs)

    buf, announced = fixture_zip(segment)
    with patch.object(ZipFile, "open", open_checked):
        rows, capacity, audits = issue.texas_archive_projection(source, original, amended, buf, announced, schema)
    assert member_names == [issue.MEMBERS["geo_header"], issue.MEMBERS["segment_01"]]
    assert len(rows) == 14 and all(row.code.startswith("48") for row in rows)
    assert capacity["county_families_with_distinct_same_digit_width_triad_plus_foil"] == 1
    assert audits["geo_header"]["rows_with_invalid_utf8_in_excluded_fields"] == 1
    corrupted = deepcopy(segment)
    corrupted[3][si["P0010001"]] = "73"
    buf, announced = fixture_zip(corrupted)
    rejected(lambda: issue.texas_archive_projection(source, original, amended, buf, announced, schema),
             "pop100_segment01_disagreement")


def invented_rows(ancestor, count):
    rows = []
    for index in range(1, count + 1):
        county = f"48{index:03d}"
        for tract, value in enumerate((1341, 2462, 3573, 4684), 1):
            code = county + f"{tract:06d}"
            rows.append(ancestor.Tract(county, code, "1400000US" + code, index * 10 + tract, value, value))
    return tuple(rows)


def rejected(action, reason):
    try:
        action()
    except ValueError as error:
        assert reason in str(error), str(error)
    else:
        raise AssertionError("expected fail-closed behavior")


def enrollment(model_root, ohio_grade):
    ancestor, custody, codec_authority, numerical = issue.load_dependencies()
    import ohio_roles
    roles = issue.texas_roles()
    assert ohio_roles.GEOID.pattern.startswith("39") and roles.GEOID.pattern.startswith("48")
    texas_generated_archive(ancestor)
    issue.check_ohio_grade(ohio_grade, codec_authority)
    history = issue.check_history(ROOT / "HISTORY_AUTHORITY.json", issue.sha((ROOT / "HISTORY_AUTHORITY.json").read_bytes()), roles)
    actual_codec = numerical.NumericalCodec(model_root)
    # Keep the real tokenizer and its original raw continuation ABI threaded
    # through all 1,728 generated Texas views with the real position quotas.
    source = issue.TexasProjection(invented_rows(ancestor, 49), {"state": "Texas", "ohio_archive_opened": False})
    reserved = history | {"tract_exclusions": ["48049000001"]}
    choice = issue.nominate(roles, source, reserved, actual_codec, KEY)
    assert choice.audit["selected_families"] == 48 and choice.audit["matched_position_counts"] == [12] * 4
    assert choice.audit["counts"]["reserved_counties"] == 1
    assert all(candidate.candidate.county != "48049" for _, candidate in choice.assigned)
    pair, failures = issue.prefill_payload(roles, choice, actual_codec, KEY, numerical, codec_authority)
    assert pair is not None and failures == 0
    worker, owner = pair
    assert set(worker) == {"study", "rows"} and set(owner) == {"study", "rows", "source_families"}
    assert len(worker["rows"]) == len(owner["rows"]) == 1728 and len(owner["source_families"]) == 48
    assert [x["id"] for x in worker["rows"]] == [x["id"] for x in owner["rows"]]
    for row, gold in zip(worker["rows"], owner["rows"], strict=True):
        assert set(row) == {"id", "input_ids"} and len(row["input_ids"]) <= 160
        tokens = row["input_ids"]
        assert tokens[-2:] == (16533, 25)
        text = actual_codec.user_text(tokens[:-2])
        assert text.startswith(issue.EXPECTED_HEADER) and "Ohio" not in text and "Texas" not in text
        _, query, _, expected = roles.independent_read(text)
        assert query.startswith("48") and gold["answer_token_id"] == (362, 426, 356)[expected]
    with tempfile.TemporaryDirectory() as temporary:
        args = SimpleNamespace(out=Path(temporary), job="123", protocol_sha256="a"*64,
                               history_sha256="b"*64, stage_sha256="c"*64)
        path, digest = issue.publish(args, custody, source, choice, pair, 0)
        assert sha256(path.read_bytes()).hexdigest() == digest
        receipt = json.loads(path.read_bytes())
        assert receipt["geometry_pass"] and receipt["view_count"] == 1728
        assert set(receipt["artifacts"]) == {"worker_wire_sha256", "owner_orientation_sha256"}
        assert not any(row["id"] in path.read_text() for row in worker["rows"])
        assert path.parent.stat().st_mode & 0o777 == 0o700
        assert (path.parent/"owner/orientation.private.json").stat().st_mode & 0o777 == 0o600
        good_prefill = actual_codec.prefill
        calls = 0

        def one_failure(body, original):
            nonlocal calls
            calls += 1
            if calls == 37:
                raise numerical.PrefillUnavailable("invented_failure")
            return good_prefill(body, original)

        with patch.object(actual_codec, "prefill", side_effect=one_failure):
            no, failed = issue.prefill_payload(roles, choice, actual_codec, KEY, numerical, codec_authority)
        assert no is None and failed == 1 and calls == 1728
        args.job = "124"
        path, _ = issue.publish(args, custody, source, choice, no, failed)
        stop = json.loads(path.read_bytes())
        assert not stop["geometry_pass"] and stop["artifacts"] == {} and stop["view_count"] == 0
        assert stop["failure_category"] == "fixed_prefill_geometry"
        assert list(path.parent.iterdir()) == [path]
    print("generated Texas ZIP, byte-exact tokenizer, 48×36 balance, labels, and fail-closed issuance passed")


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--model-root", type=Path, required=True)
    cli.add_argument("--ohio-grade", type=Path, required=True)
    args = cli.parse_args()
    enrollment(args.model_root, args.ohio_grade)
