"""Invented byte substitutions and Census join parity. No production archives."""

from copy import deepcopy
from io import BytesIO
import json
from random import Random
from unittest.mock import patch
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile

import census_capacity as original
from fixture_census_capacity import mock_data, rejected
import census_projected_capacity as amended
from zip_metadata import EOCD, parse_central, parse_tail


class NamedRecords(BytesIO):
    def __init__(self, name, value):
        super().__init__(value)
        self.name = name


def encode(rows, ending=b"\n"):
    return b"".join(b"|".join(item if type(item) is bytes else item.encode("utf-8") for item in row) + ending for row in rows)


def _old(geo, segment, authority, schema):
    info = schema["geo_header"], schema["segment_01"]
    gh, sg = [original.records(BytesIO(raw), entry["fields"], len(raw), "|") for raw, entry in zip((geo, segment), info)]
    return original.county_capacity(gh, sg, authority, schema)


def _new(geo, segment, authority, schema):
    audits = {member: amended.empty_audit() for member in ("geo_header", "segment_01")}
    gh, sg = [amended.projected_records(BytesIO(raw), schema[member]["fields"], len(raw), "|", audits[member])
              for member, raw in zip(audits, (geo, segment))]
    return original.county_capacity(gh, sg, authority, schema), audits


def _used_reject(action):
    try:
        action()
    except amended.UsedFieldError as exc:
        assert str(exc) == "non_ascii_analytically_used_field"
    else:
        raise AssertionError("analytically used invalid bytes were admitted")


def tests(lock):
    schema = lock["schema"]
    authority = lock["states"]["Ohio"] | {"county_metadata_ceiling": 3, "required_foil_county_families": 1}
    geo, segment = mock_data(schema)
    geo[3][87] = "invented bibliothèque 🐍"
    baseline = _old(encode(geo, b"\r\n"), encode(segment), authority, schema)
    clean, audits = _new(encode(geo, b"\r\n"), encode(segment), authority, schema)
    assert baseline == clean
    assert audits == {member: {"publisher_rows": 18, "rows_with_invalid_utf8_in_excluded_fields": 0} for member in audits}

    ignored_geo, ignored_segment = deepcopy(geo), deepcopy(segment)
    ignored_geo[3][87] = b"invented_opaque_\x96"
    ignored_geo[3][80] = b"also_ignored_\xff"
    ignored_segment[0][5] = b"\xed\xa0\x80"  # P0010001 for a county row is unaccessed.
    ignored_segment[4][148] = b"\xc0\x80"
    result, audits = _new(encode(ignored_geo), encode(ignored_segment), authority, schema)
    assert result == baseline
    assert audits == {"geo_header": {"publisher_rows": 18, "rows_with_invalid_utf8_in_excluded_fields": 1},
                      "segment_01": {"publisher_rows": 18, "rows_with_invalid_utf8_in_excluded_fields": 2}}
    try:
        _old(encode(ignored_geo), encode(ignored_segment), authority, schema)
    except UnicodeDecodeError:
        pass
    else:
        raise AssertionError("original UTF-8 stop was not reproduced")

    for member, row_index, field, word in (("geo", 3, 90, b"1\xff"), ("seg", 3, 5, b"\xe2"),
                                          ("geo", 17, 1, b"O\xe9"), ("geo", 3, 8, "é"),
                                          ("seg", 0, 4, b"1\xfe")):
        first, second = deepcopy(ignored_geo), deepcopy(ignored_segment)
        (first if member == "geo" else second)[row_index][field] = word
        _used_reject(lambda: _new(encode(first), encode(second), authority, schema))

    wrong_population = deepcopy(ignored_segment)
    wrong_population[3][5] = "0"
    rejected(lambda: _new(encode(ignored_geo), encode(wrong_population), authority, schema), "pop100_segment01_disagreement")
    wrong_geocode = deepcopy(ignored_geo)
    wrong_geocode[3][9] = "39111000001"
    rejected(lambda: _new(encode(wrong_geocode), encode(ignored_segment), authority, schema), "publisher_geocode_identity")
    wrong_order = deepcopy(ignored_segment)
    wrong_order[3], wrong_order[4] = wrong_order[4], wrong_order[3]
    rejected(lambda: _new(encode(ignored_geo), encode(wrong_order), authority, schema), "publisher_record_join_or_order")
    rejected(lambda: _new(encode(ignored_geo), encode(ignored_segment[:-1]), authority, schema), "publisher_record_count_disagreement")
    extra_pipe = deepcopy(ignored_geo)
    extra_pipe[3][87] = b"embedded|pipe"
    rejected(lambda: _new(encode(extra_pipe), encode(ignored_segment), authority, schema), "publisher_record_width")
    raw = encode(ignored_geo)
    rejected(lambda: list(amended.projected_records(BytesIO(raw), 97, len(raw) + 1, "|", amended.empty_audit())),
             "member_expanded_size_drift")

    def fixture_run(_directory, _acquisition, _pin):
        results = {}
        for state, actual in lock["states"].items():
            shape = actual | {"county_metadata_ceiling": 3, "required_foil_county_families": 1}
            a, b = deepcopy(ignored_geo), deepcopy(ignored_segment)
            for row in a:
                row[1], row[12] = shape["state_abbreviation"], shape["state_fips"]
                row[8], row[9] = row[8][:9] + shape["state_fips"] + row[8][11:], shape["state_fips"] + row[9][2:]
            for row in b:
                row[1] = shape["state_abbreviation"]
            source = (encode(a), encode(b))
            members = ("geo_header", "segment_01")
            rows = [original.records(NamedRecords(shape["opened_members"][key], data), schema[key]["fields"], len(data), "|")
                    for key, data in zip(members, source)]
            results[state] = original.county_capacity(*rows, shape, schema)
        return {"state_capacities": results, "model_role_created": False}

    with patch.object(original, "run", fixture_run):
        receipt = amended.run(None, None, None)
    assert receipt["model_role_created"] is False
    assert receipt["projection_amendment"]["members_by_state"] == {state: audits for state in lock["states"]}
    text = json.dumps(receipt)
    assert "invented_opaque" not in text and "123456001" not in text and "39001000001" not in text
    _zip_fixture(ignored_geo, ignored_segment, authority, schema, baseline, audits)


def _zip_fixture(geo, segment, authority, schema, baseline, baseline_audits):
    stream = BytesIO()
    opened_members = authority["opened_members"]
    with ZipFile(stream, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr(opened_members["geo_header"], encode(geo))
        archive.writestr("unopened_02.pl", b"\xff|must stay unopened")
        archive.writestr(opened_members["segment_01"], encode(segment))
        archive.writestr("unopened_03.pl", b"\xff|must stay unopened")
    data = stream.getvalue()
    count, offset, length = parse_tail(data[-EOCD.size:], len(data))
    members = parse_central(data[offset:offset + length], count, offset)
    roles = {name: role for role, name in opened_members.items()}
    actual = {}

    def counted(member_stream, width, size, delimiter):
        role = roles[member_stream.name]
        audit = actual[role] = amended.empty_audit()
        return amended.projected_records(member_stream, width, size, delimiter, audit)

    with patch.object(original, "records", counted):
        assert original._capacity(stream, authority | {"members": members}, schema) == baseline
    assert actual == baseline_audits
    damaged = bytearray(data)
    damaged[offset + 16] ^= 1  # Invented central-directory geoheader CRC only.
    broken_members = parse_central(bytes(damaged[offset:offset + length]), count, offset)
    with patch.object(original, "records", counted):
        try:
            original._capacity(BytesIO(damaged), authority | {"members": broken_members}, schema)
        except BadZipFile as exc:
            assert "Bad CRC" in str(exc)
        else:
            raise AssertionError("amended reading bypassed the original ZIP CRC check")


def utf8_fixture():
    rng = Random(7703)
    examples = [bytes((value,)) for value in range(256)] + [rng.randbytes(rng.randrange(1, 45)) for _ in range(5_000)]
    examples += [text.encode("utf-8") for text in ("日本語", "José", "\u0080\u07ff\u0800\ud7ff\ue000\uffff\U0010ffff")]
    examples += [b"\xed\xa0\x80", b"\xf4\x90\x80\x80", b"\xe0\x80\x80", b"\xf0\x80\x80\x80", b"ab\xc2|\x80"]
    for raw in examples:
        try:
            raw.decode("utf-8", "strict")
            native = True
        except UnicodeDecodeError:
            native = False
        assert amended._utf8_valid(raw) == native


if __name__ == "__main__":
    tests(amended._bindings())
    utf8_fixture()
    print("invented Census byte projection, used-field rejection and exact source-count parity passed")
