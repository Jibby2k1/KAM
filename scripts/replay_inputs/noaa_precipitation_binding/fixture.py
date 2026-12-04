"""Generated qualification tests without using any NOAA data or role tape."""

from datetime import date
from itertools import product

from qualify import (
    Facility, census, facility_families, greedy_lane, grid_choices, isolated_axis_oracle, is_checkerboard,
    load_prospect, observations, same_source_days,
)


def line(station, month, cells):
    body = "".join(f"{amount:5d}{flag}{quality}{source}"
                   for amount, flag, quality, source in (cells.get(i, (-9999, " ", " ", " "))
                                                         for i in range(1, 32)))
    return f"{station}2025{month:02}PRCP{body}".encode()


def check():
    conf, _ = load_prospect()
    station = "USW00000001"
    monthly = line(station, 2, {1: (0, " ", " ", "W"), 2: (10, " ", " ", "W"), 3: (0, "T", " ", "W"),
                                4: (0, "P", " ", "W"), 5: (10, " ", "D", "W"), 6: (10, " ", " ", "S"),
                                29: (10, " ", " ", "W")})
    parsed = observations(monthly, station, conf)
    assert parsed == {date(2025, 2, 1): (0, "W"), date(2025, 2, 2): (10, "W")}
    try:
        observations(monthly + b"\n" + monthly, station, conf)
    except ValueError as error:
        assert "more than once" in str(error)
    else:
        raise AssertionError("a repeated station-day was accepted")

    grids = [((a, b), (c, d)) for a, b, c, d in product((False, True), repeat=4)]
    checked = [rows for rows in grids if is_checkerboard(rows)]
    assert len(checked) == 2
    assert all(isolated_axis_oracle(rows) == (2, 2) for rows in checked)
    for value in checked:
        assert is_checkerboard(value[::-1])
        assert is_checkerboard(tuple(row[::-1] for row in value))

    days = [date(2025, 1, i) for i in (1, 2, 16, 19, 26)]
    left = {key: (0, "1") for key in days}
    right = {key: (10, "1") for key in days}
    left.update({days[1]: (0, "W"), days[2]: (10, "1"), days[4]: (1, "1")})
    right.update({days[1]: (10, "W"), days[2]: (0, "1")})
    calendar = same_source_days(left, right, conf)
    assert days[4] not in {day for source_days in calendar.values() for day, _ in source_days}
    scored = list(grid_choices(calendar, conf["min_days_between_dates"], checkerboards_only=True))
    assert [(first, last) for first, last, _ in scored] == [(days[0], days[2])]

    ids = ("left", "right")
    data = [(ids[0], ids[1], {"W": [(day, (True, True)) for day in days]})]
    swapped = [(ids[0], ids[1], {"W": [(day, (bool(i % 2), not i % 2)) for i, day in enumerate(days)]})]
    family = {name: name for name in ids}
    preset_filler = list(greedy_lane("filler", data, family, conf, set()))
    changed_filler = list(greedy_lane("filler", swapped, family, conf, set()))
    assert preset_filler and [item[:2] for item in preset_filler] == [item[:2] for item in changed_filler]
    assert all(not is_checkerboard(cells) for _, _, cells in preset_filler)

    facilities = {name: Facility(name, latitude, -100., "TX")
                  for name, latitude in (("a", 27.), ("b", 27.2), ("c", 27.4), ("d", 30.))}
    families = facility_families(facilities, 30)
    assert families["a"] == families["b"] == families["c"] != families["d"]
    outcome = census({name: left if name in ("a", "b") else right for name in facilities}, facilities, conf)
    assert outcome["pilot_family_count"] == 2 and outcome["valid_record_count"] == 20
    assert outcome["potential_distinct_family_station_pair_count"] == 2
    assert set(outcome) >= {"selected_family_count_across_lanes", "selected_distinct_calendar_dates_across_lanes"}
    assert "rows" not in outcome and "labels" not in outcome

    print("Generated NOAA flag, duplicate, two-factor balance, date/source, geographic family, and blind filler checks passed.")


if __name__ == "__main__":
    check()
