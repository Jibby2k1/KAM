"""Deterministic off-corpus checks of the visible geometry."""
from collections import namedtuple
import json

import geometry_e633 as geometry


Cell = namedtuple("Cell", "value header row_span column_span", defaults=(False, 1, 1))


def normalize(value):
    return " ".join(value.casefold().split())


def main():
    repeated = [
        (Cell("Name", True), Cell("Score", True), Cell("Team", True)),
        (Cell("Alpha", True), Cell("1"), Cell("A")),
        (Cell("Beta", True), Cell("1"), Cell("A")),
    ]
    masks, anchors, fallback = geometry.eligible_masks(repeated, normalize)
    assert not fallback
    assert anchors[4] == ("alpha", "score") and anchors[7] == ("beta", "score")
    assert anchors[5] == ("alpha", "team") and anchors[8] == ("beta", "team")
    assert masks[2] - masks[0] == {4, 5, 7, 8}
    assert masks[1] == masks[0]
    assert geometry.eligible_masks([(Cell("", True), Cell(" "))], normalize)[0] == (
        frozenset(), frozenset(), frozenset())
    row_span = [(Cell("Wide", True, 2, 2), Cell("Other", True)), (Cell("x"),)]
    assert geometry.independently_place(row_span)[2] == geometry.Rectangle(1, 2, 2, 3)
    impossible = [(Cell("X", True, 3, 1), Cell("Y")), (Cell("Y"),)]
    error_lanes, error_anchors, fallback = geometry.eligible_masks(impossible, normalize)
    assert fallback and error_lanes[2] == error_lanes[0] and not any(any(a) for a in error_anchors)
    assert geometry.independently_place([(Cell("Huge", True, 1, 8192),)]) is None
    print(json.dumps({"fixture_only": True, "repeat_cells_resolved": len(masks[2] - masks[0]),
                      "exact_two_placements": True, "exact_two_header_searches": True,
                      "identified_spanning_and_cap_fallback": True}, sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
