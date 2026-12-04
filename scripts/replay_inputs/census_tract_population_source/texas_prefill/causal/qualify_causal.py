"""Exact source geometry and fixed, blind Texas discovery pairing."""

from dataclasses import dataclass, field
from hashlib import sha256
from itertools import combinations
import json

from numerical_formats import PrefillUnavailable

DISCOVERY_WIRE = "kam-census-texas-causal-discovery-wire-v1"
DISCOVERY_OWNER = "kam-census-texas-causal-discovery-owner-v1"
CONFIRM_RESERVATION = "kam-census-texas-causal-confirmation-reservation-v1"
PREFIX_IDS = (16533, 25)
ANSWER_IDS = (362, 426, 356)
PAIR_KINDS = ("target_swap", "equal_target_swap")
TOTAL_PER_POSITION, ROLE_PER_POSITION = (12, 12, 12, 12), (6, 6, 6, 6)
ROW_PAIRS = tuple(combinations(range(6), 2))


@dataclass(frozen=True, repr=False)
class QualifiedGrid:
    items: tuple = field(repr=False)
    input_ids: tuple = field(repr=False)
    row_spans: tuple = field(repr=False)
    value_spans: tuple = field(repr=False)
    preoption_index: int
    answer_prefix_start: int
    answer_readout_index: int
    edges: tuple = field(repr=False)


def exact(condition, message):
    if not condition:
        raise ValueError(message)


def stable_digest(value):
    return sha256((json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()).hexdigest()


def char_line_spans(text, header):
    exact(text.startswith(header), "unexpected approved table header")
    start = len(header)
    result = []
    for _ in range(4):
        stop = text.find("\n", start)
        exact(start < stop, "missing table row line break")
        result.append((start, stop+1))
        start = stop+1
    return tuple(result)


def qualify_registered_grid(roles, qualify_bare, views, codec, *, max_tokens):
    """Extend the existing 36-view qualifier without changing body, labels or options."""
    items = qualify_bare(views, codec, max_tokens=max_tokens)
    whole_rows, prefills = [], []
    for item in items:
        source = item.source
        encoding = codec.encode(source.text)
        exact(encoding.ids == item.ids, "approved codec replay changed ordinary output words")
        chars = char_line_spans(source.text, roles.HEADER)
        if chars[-1][1] != source.question_span[0]:
            raise roles.GeometryStop("whole_table_end_mismatch")
        try:
            rows = tuple(roles.payload_words(encoding.offsets, span) for span in chars)
        except roles.GeometryStop as error:
            raise roles.GeometryStop("whole_row_not_exact_token_span") from error
        if (any(a[1] != b[0] for a, b in zip(rows, rows[1:]))
                or any(not (start <= value_lo < value_hi <= stop)
                       for (start, stop), (value_lo, value_hi) in zip(rows, item.value_words, strict=True))
                or len({hi-lo for p, (lo, hi) in enumerate(rows) if p != source.foil_position}) != 1
                or rows[-1][1] >= item.preoption):
            raise roles.GeometryStop("whole_row_range_or_width_mismatch")
        try:
            prefill = codec.prefill(source.text, item.ids)
        except PrefillUnavailable as error:
            raise roles.GeometryStop("fixed_answer_prefix_or_continuation_failed") from error
        if prefill != item.ids + PREFIX_IDS or len(prefill) > max_tokens:
            raise roles.GeometryStop("fixed_answer_prefix_or_width_failed")
        whole_rows.append(rows)
        prefills.append(prefill)

    baseline = items[0]
    rows = whole_rows[0]
    if any(row != rows for row in whole_rows) or any(len(p) != len(prefills[0]) for p in prefills):
        raise roles.GeometryStop("causal_token_range_drift")
    table, queried, _, _ = roles.independent_read(baseline.source.text)
    physical = tuple(table)
    target_position = physical.index(queried)
    condition = len(items) == 36 and len({item.source.foil_position for item in items}) == 1
    exact(condition and target_position != baseline.source.foil_position, "bad nominated printed query/foil geometry")

    by_layout = {(item.source.assignment_index, item.source.menu_order): index for index, item in enumerate(items)}
    if len(by_layout) != 36:
        raise roles.GeometryStop("causal_layout_missing_or_duplicated")
    edges = []
    for menu_order in roles.ORDERS:
        for a, b in ROW_PAIRS:
            left, right = by_layout[a, menu_order], by_layout[b, menu_order]
            item_a, item_b = items[left], items[right]
            table_a, query_a, options_a, answer_a = roles.independent_read(item_a.source.text)
            table_b, query_b, options_b, answer_b = roles.independent_read(item_b.source.text)
            exact(tuple(table_a) == tuple(table_b) == physical and query_a == query_b == queried and options_a == options_b,
                  "surface paired tables, question, or menu changed")
            changed = tuple(p for p, key in enumerate(physical) if table_a[key] != table_b[key])
            if len(changed) != 2:
                continue
            low, high = [physical[p] for p in changed]
            exact(table_a[low] == table_b[high] and table_a[high] == table_b[low]
                  and baseline.source.foil_position not in changed, "source move is not a native payload transposition")
            kind = "target_swap" if target_position in changed else "equal_target_swap"
            exact((answer_a != answer_b) is (kind == "target_swap")
                  and answer_a == item_a.source.answer_index and answer_b == item_b.source.answer_index,
                  "typed transposition gold relationship changed")
            slots = [{*range(*baseline.value_words[p])} for p in changed]
            edited = {i for i, (x, y) in enumerate(zip(prefills[left], prefills[right], strict=True)) if x != y}
            if not edited.issubset(slots[0] | slots[1]) or not all(edited & s for s in slots):
                raise roles.GeometryStop("a_pair_changed_nonpayload_words_or_lost_numeric_edit")
            edges.append((left, right, kind, changed))
    exact(len(edges) == 54 and sum(kind == "target_swap" for _, _, kind, _ in edges) == 36
          and sum(kind == "equal_target_swap" for _, _, kind, _ in edges) == 18,
          "full same-menu transposition graph changed")
    for partner in range(4):
        if partner != target_position and partner != baseline.source.foil_position:
            exact(sum(kind == "target_swap" and partner in changes for _, _, kind, changes in edges) == 18,
                  "one registered target carrier partner is missing")
    return QualifiedGrid(items, tuple(prefills), rows, baseline.value_words, baseline.preoption,
                         len(baseline.ids), len(prefills[0])-1, tuple(edges))


def select_role(roles, projection, codec, key, reserved, *, candidate_limit, max_tokens):
    """Keep the original fixed candidate cap and solve both role quotas jointly."""
    from unittest.mock import patch

    bare = roles.qualify_grid

    def extended(views, tokenizer, *, max_tokens):
        return qualify_registered_grid(roles, bare, views, tokenizer, max_tokens=max_tokens)

    with patch.object(roles, "qualify_grid", extended):
        chosen = roles.select_ohio(projection.tracts, owner_key=key, codec=codec, candidate_limit=candidate_limit,
                                  max_tokens=max_tokens, county_exclusions=reserved, quotas=TOTAL_PER_POSITION)
    survey = chosen.audit | {"state": "Texas"}
    if not survey["source_passed"]:
        return (), (), survey
    discovery, confirmation = [], []
    for position, count in enumerate(ROLE_PER_POSITION):
        matches = [(p, n) for p, n in chosen.assigned if p == position]
        exact(len(matches) == 2*count, "joint role strength changed after the immutable solve")
        matches.sort(key=lambda item: (roles.opaque(key, "causal-role-order", item[1].candidate.county),
                                       item[1].candidate.county))
        discovery.extend(matches[:count])
        confirmation.extend(matches[count:])
    assigned = {n.candidate.county for _, n in discovery + confirmation}
    exact(len(assigned) == 48 and assigned.isdisjoint(reserved), "causal roles share counties with a reserved source")
    return tuple(discovery), tuple(confirmation), survey


def grid_digest(grid):
    # Hash complete prefilled words, exact ranges and schedule, never issue a confirmation wire.
    return stable_digest({"input_ids": grid.input_ids, "edges": grid.edges, "row_spans": grid.row_spans,
                         "value_spans": grid.value_spans, "preoption_index": grid.preoption_index,
                         "answer_prefix_start": grid.answer_prefix_start,
                         "answer_readout_index": grid.answer_readout_index})


def compile_roles(roles, key, discovery, confirmation):
    """Build the discovery wire only after both complete source roles exist."""
    exact(len(discovery) == len(confirmation) == sum(ROLE_PER_POSITION), "both balanced source roles are required")
    for position, expected in enumerate(ROLE_PER_POSITION):
        exact(sum(p == position for p, _ in discovery) == sum(p == position for p, _ in confirmation) == expected,
              "discovery or confirmation printed position balance changed")
    def handle(nominee):
        return roles.opaque(key, "causal-family", nominee.candidate.county)
    confirm = []
    for position, nominee in confirmation:
        candidate = nominee.candidate
        confirm.append({"family_id": handle(nominee), "target_row": position,
                        "member_logrecnos": [row.logrecno for row in (*candidate.carriers, candidate.foil)],
                        "geometry_sha256": grid_digest(nominee.positions[position])})
    exact(len({row["family_id"] for row in confirm}) == 24, "duplicate opaque confirmation token")
    reservation = {"study": CONFIRM_RESERVATION, "rows": sorted(confirm, key=lambda row: row["family_id"])}

    views, labels, cases, sources = [], {}, [], []
    for position, nominee in discovery:
        candidate = nominee.candidate
        family = handle(nominee)
        grid = nominee.positions[position]
        local_ids = []
        for item, ids in zip(grid.items, grid.input_ids, strict=True):
            original = item.source
            identity = roles.opaque(key, "causal-discovery-view", family, original.assignment_index, original.menu_order)
            local_ids.append(identity)
            views.append({"id": identity, "case_id": family, "input_ids": ids})
            labels[identity] = {"id": identity, "family": family, "position": position,
                                "assignment_index": original.assignment_index, "menu_order": original.menu_order,
                                "answer_token_id": ANSWER_IDS[original.answer_index]}
        pairs = []
        for a, b, kind, changed in grid.edges:
            left, right = sorted((local_ids[a], local_ids[b]))
            edge_id = roles.opaque(key, "causal-discovery-pair", family, left, right, kind)
            pairs.append({"id": edge_id, "left": left, "right": right, "kind": kind, "changed_rows": changed})
        cases.append({"id": family, "target_row": position, "row_spans": grid.row_spans,
                      "value_spans": grid.value_spans, "preoption_index": grid.preoption_index,
                      "answer_prefix_start": grid.answer_prefix_start,
                      "answer_readout_index": grid.answer_readout_index,
                      "pairs": sorted(pairs, key=lambda row: row["id"])})
        sources.append({"family": family, "position": position, "county": candidate.county,
                        "carrier_rows": [vars(row).copy() for row in candidate.carriers], "foil_row": vars(candidate.foil).copy()})
    views.sort(key=lambda row: (roles.opaque(key, "causal-discovery-order", row["id"]), row["id"]))
    exact(len(views) == len(labels) == 864 and len(cases) == len(sources) == 24
          and {row["id"] for row in cases}.isdisjoint(row["family_id"] for row in confirm),
          "opaque discovery shape or sealed confirmation separation changed")
    wire = {"study": DISCOVERY_WIRE, "rows": views, "cases": sorted(cases, key=lambda row: row["id"])}
    owner = {"study": DISCOVERY_OWNER, "rows": [labels[row["id"]] for row in views],
             "source_families": sorted(sources, key=lambda row: row["family"])}
    return wire, owner, reservation
