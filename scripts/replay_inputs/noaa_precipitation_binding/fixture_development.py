"""Generated tests for the metadata freeze and strict 2025 response scope."""

from datetime import date
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from qualify import Facility, digest, greedy_lane, isolated_axis_oracle, is_checkerboard
from qualify_development import (
    CATALOG_DIGESTS, accepted_catalog, admit_reconstructed_metadata, aggregate_capacity, blocks, choose_roster,
    read_daily, load_design, seal_metadata,
)


def fixture_catalog(cfg):
    import json
    native = {"id": "USW00000001", "dataTypes": [{"id": "PRCP", "startDate": "2024-01-01", "endDate": "2025-12-31", "coverage": 95}]}
    wrong = {"id": "USW00000002", "dataTypes": [{"id": "PRCP", "startDate": "2025-02-01", "endDate": "2025-12-31", "coverage": 95}]}
    value = {"id": "USW00000003", "dataTypes": [{"id": "PRCP", "startDate": "2024-02-01", "endDate": "2025-12-31", "coverage": 53}]}
    payload = json.dumps({"totalCount": 1, "results": [{"stations": [native, wrong, value]}]}).encode()
    assert accepted_catalog(payload, cfg) == ({"USW00000001"}, 1, 1)
    sealed = {"decision": "metadata_capacity_pass", "ordered_roster_sha256": "foo", CATALOG_DIGESTS: {"x": "1"}}
    reconstruction = sealed | {CATALOG_DIGESTS: {"x": "2"}}
    admit_reconstructed_metadata(reconstruction, sealed)
    try:
        admit_reconstructed_metadata(reconstruction | {"ordered_roster_sha256": "different"}, sealed)
    except ValueError as error:
        assert "ordered_roster_sha256" in str(error)
    else:
        raise AssertionError("changed metadata roster was accepted")
    with TemporaryDirectory() as scratch:
        path = Path(scratch) / "new-lock.json"
        assert seal_metadata(path, sealed) == digest(path.read_bytes())
        try:
            seal_metadata(path, reconstruction)
        except FileExistsError:
            pass
        else:
            raise AssertionError("a new assignment overwrote the metadata lock")


def fixture_roster(cfg):
    choices = {block: set() for block, _ in blocks(cfg)}
    choices["1-1"] = {"P", "neighbor", "remote_alias", "acceptable", "another", "wrong_block"}
    places = {key: Facility(key, lat, lon, "CA") for key, (lat, lon) in {
        "P": (33, -122), "neighbor": (33.1, -122), "remote_alias": (35, -123),
        "acceptable": (34.5, -124), "another": (32, -120), "wrong_block": (45, -119),
    }.items()}
    alias = {key: key if key != "remote_alias" else "P" for key in choices["1-1"]}
    roster, counts = choose_roster(choices, places, alias, cfg, {"P"})
    assert {x[2] for x in roster} == {"acceptable", "another"}
    assert counts["1-1"] == {"diagnostic": 1, "filler": 1}


def fixture_measurement(cfg):
    header = 'STATION,DATE,PRCP,PRCP_ATTRIBUTES\n'
    values = ('U,2025-01-01,0,",,W,"\nU,2025-01-02,1.2,",,W,"\n'
              'U,2025-01-03,0,"T,,W,"\nU,2025-01-04,1.0,",X,W,"\n'
              'U,2025-01-05,0.1,",,7,"\nU,2025-01-06,,""\n'
              'U,2025-01-07,0.01,",,W,"\nU,2025-01-08,0,""\n')
    output, counts = read_daily((header + values).encode(), ("U",), cfg)
    assert output == {"U": {date(2025, 1, 1): (0, "W"), date(2025, 1, 2): (12, "W")}}
    assert counts["reported_station_days"] == 8 and counts["usable_endpoint_days"] == 2
    assert counts["missing_amount"] == 1 and counts["clean_days_between_endpoints"] == 1
    assert counts["excluded_non_native_or_invalid_amount"] == 1 and counts["excluded_missing_or_unrecognized_flags"] == 1
    for row in ('U,2026-01-01,0,",,W,"\n', 'V,2025-01-01,0,",,W,"\n',
                'U,2025-01-01,0,",,W,"\n'):
        try:
            read_daily((header + values + row).encode(), ("U",), cfg)
        except ValueError:
            continue
        raise AssertionError("an out-of-scope or duplicate metric response was accepted")


def fixture_leakage(cfg):
    shapes = [((a, b), (c, d)) for a, b, c, d in product((False, True), repeat=4) if is_checkerboard(((a, b), (c, d)))]
    assert len(shapes) == 2 and all(isolated_axis_oracle(shape) == (2, 2) for shape in shapes)
    dates = [date(2025, 1, i) for i in (1, 2, 18, 27)]
    constant = [("F1", "F2", {"W": [(d, (False, False)) for d in dates]})]
    mixed = [("F1", "F2", {"W": [(d, (bool(i % 2), not i % 2)) for i, d in enumerate(dates)]})]
    config = {"salt": cfg["source_selector_salt"], "min_days_between_dates": 14}
    selected = [list(greedy_lane("filler", data, {"F1": "1", "F2": "2"}, config, set()))[0]
                for data in (constant, mixed)]
    assert selected[0][:2] == selected[1][:2] and not is_checkerboard(selected[0][2])

    config = cfg | {"minimum_station_usable_endpoint_dates": 2}
    rows = {
        "F1": {d: (0, "W") for d in dates[:2]}, "F2": {d: (0, "W") for d in dates[:2]},
        "D1": {dates[0]: (0, "W"), dates[2]: (10, "W")},
        "D2": {dates[0]: (10, "W"), dates[2]: (0, "W")},
    }
    roster = [("1-1", "filler", "F1"), ("1-1", "filler", "F2"),
              ("1-1", "diagnostic", "D1"), ("1-1", "diagnostic", "D2")]
    result = aggregate_capacity(roster, rows, config)
    assert result["selected_diagnostic_checkerboards"] == 1
    assert result["selected_filler_noncheckerboards"] == 0 and not result["passes"]


if __name__ == "__main__":
    config, _, _, _ = load_design()
    for test in (fixture_catalog, fixture_roster, fixture_measurement, fixture_leakage):
        test(config)
    print("Generated western roster, site alias exclusions, scoped flagged metric CSV, blind fillers and source stop passed.")
