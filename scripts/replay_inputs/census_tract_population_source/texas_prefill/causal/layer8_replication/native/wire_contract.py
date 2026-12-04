"""Validate Texas layer-8 replication geometry without opening labels or confirmation."""

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import re

from residual_core import require


STUDY = "kam-census-texas-layer8-replication-wire-v1"
EFFECTS = ("target_swap", "equal_target_swap")
PREFIX = (16533, 25)
CHAT = (128009, 128006, 78191, 128007, 271)
BOS, VOCAB = 128000, 128256
HEX = re.compile(r"[0-9a-f]{64}\Z", re.ASCII)


@dataclass(frozen=True)
class Edge:
    id: str
    left: str
    right: str
    kind: str
    changed: tuple


@dataclass(frozen=True)
class Case:
    id: str
    target_row: int
    row_spans: tuple
    value_spans: tuple
    preoption: int
    prefix_start: int
    readout: int
    views: dict = field(repr=False)
    edges: tuple = field(repr=False)

    @property
    def width(self):
        return self.readout+1


def identity(value):
    return type(value) is str and HEX.fullmatch(value) is not None


def exact(value, *names):
    return type(value) is dict and set(value) == set(names)


def index(value):
    return type(value) is int and value >= 0


def intervals(group):
    require(type(group) is list and len(group) == 4 and all(
        type(span) is list and len(span) == 2 and all(index(x) for x in span) and 0 < span[0] < span[1] for span in group),
        "expected four exact half-open row spans")
    return tuple(tuple(span) for span in group)


def validate_case(item, views):
    require(exact(item, "id", "target_row", "row_spans", "value_spans", "preoption_index", "answer_prefix_start",
                  "answer_readout_index", "pairs") and identity(item["id"])
            and index(item["target_row"]) and item["target_row"] < 4, "non-discovery or malformed Texas case")
    rows, values = intervals(item["row_spans"]), intervals(item["value_spans"])
    target, readout, prefix, preoption = (item[key] for key in (
        "target_row", "answer_readout_index", "answer_prefix_start", "preoption_index"))
    require(all(index(x) for x in (readout, prefix, preoption)) and rows[-1][1] < preoption < prefix < readout < 160
            and readout == prefix+1 and all(a[1] == b[0] for a, b in zip(rows, rows[1:]))
            and all(a <= b < c <= d for (a, d), (b, c) in zip(rows, values, strict=True)), "invalid native source bank ordering")
    require(len(views) == 36 and all(
        type(words) is list and len(words) == readout+1 and words[0] == BOS
        and tuple(words[-len(PREFIX+CHAT):]) == CHAT+PREFIX
        and all(type(word) is int and 0 <= word < VOCAB for word in words) for words in views.values()),
        "the native prompt/prefix roster changed")
    menus = Counter(tuple(words[preoption+1:]) for words in views.values())
    require(len(menus) == 6 and set(menus.values()) == {6}, "the exact six same-menu worlds were lost")
    require(type(item["pairs"]) is list and len(item["pairs"]) == 54, "incomplete fixed transposition schedule")
    edges, ordered_pairs, identifiers = [], set(), set()
    partner_count, incident = Counter(), defaultdict(Counter)
    for row in item["pairs"]:
        require(exact(row, "id", "left", "right", "kind", "changed_rows") and identity(row["id"])
                and row["id"] not in identifiers and row["left"] in views and row["right"] in views
                and row["left"] < row["right"] and (row["left"], row["right"]) not in ordered_pairs
                and row["kind"] in EFFECTS, "invalid, duplicate or non-discovery transposition")
        a, b, kind = row["left"], row["right"], row["kind"]
        changed = row["changed_rows"]
        require(type(changed) is list and len(changed) == 2
                and all(index(x) and x < 4 for x in changed) and changed[0] < changed[1]
                and (target in changed) is (kind == "target_swap")
                and len({rows[pos][1]-rows[pos][0] for pos in changed}) == 1,
                "target/changed-row mismatch or unbalanced physical width")
        left, right = views[a], views[b]
        changed_positions = {i for i, (x, y) in enumerate(zip(left, right, strict=True)) if x != y}
        allowed = [set(range(*values[pos])) for pos in changed]
        require(changed_positions.issubset(allowed[0] | allowed[1])
                and all(changed_positions & bank for bank in allowed)
                and left[preoption+1:] == right[preoption+1:], "changed inputs exceeded the two approved value slots")
        if kind == "target_swap":
            partner_count[next(pos for pos in changed if pos != target)] += 1
        incident[a][kind] += 1
        incident[b][kind] += 1
        edges.append(Edge(row["id"], a, b, kind, tuple(changed)))
        identifiers.add(row["id"])
        ordered_pairs.add((a, b))
    require(len(partner_count) == 2 and set(partner_count.values()) == {18}
            and set(incident) == set(views)
            and all(n == Counter(target_swap=2, equal_target_swap=1) for n in incident.values()),
            "a given view failed its balanced full transposition graph")
    untouched = set(range(4)) - {target, *partner_count}
    require(len(untouched) == 1 and all((edge.kind != "equal_target_swap" or set(edge.changed) == set(partner_count))
                                        for edge in edges), "the fixed foil row entered the donor schedule")
    return Case(item["id"], target, rows, values, preoption, prefix, readout, views, tuple(edges))


def validate_wire(payload):
    require(exact(payload, "study", "rows", "cases") and payload["study"] == STUDY
            and type(payload["rows"]) is list and len(payload["rows"]) == 864
            and type(payload["cases"]) is list and len(payload["cases"]) == 24,
            "worker input must be the complete layer-8 replication wire")
    grouped, seen = defaultdict(dict), set()
    for row in payload["rows"]:
        require(exact(row, "id", "case_id", "input_ids") and identity(row["id"])
                and identity(row["case_id"]) and row["id"] not in seen, "extra owner or label field in blind wire")
        grouped[row["case_id"]][row["id"]] = row["input_ids"]
        seen.add(row["id"])
    cases = tuple(validate_case(entry, grouped.pop(entry["id"], {})) for entry in payload["cases"])
    identifiers = {case.id for case in cases}
    pairs = [edge.id for case in cases for edge in case.edges]
    require(len(identifiers) == 24 and not grouped and not (identifiers & seen)
            and Counter(case.target_row for case in cases) == dict.fromkeys(range(4), 6)
            and len(set(pairs)) == 1296 and not (set(pairs) & (identifiers | seen)),
            "the blind discovery roster or pair identity changed")
    return cases
