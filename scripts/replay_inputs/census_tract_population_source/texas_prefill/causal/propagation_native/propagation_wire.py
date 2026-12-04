"""Blind Texas propagation input, reusing the predecessor's exact swap geometry."""

from collections import defaultdict
from dataclasses import dataclass, field

import wire_contract as prior

from transport_corners import SITES, require


WIRE_STUDY = "kam-census-texas-propagation-wire-v1"
CASES, SHARDS = 24, (0, 1, 2)


@dataclass(frozen=True, repr=False)
class Case:
    native: prior.Case
    late_sites: dict = field(repr=False)

    @property
    def id(self):
        return self.native.id

    @property
    def width(self):
        return self.native.width


def validate_wire(payload):
    require(prior.exact(payload, "study", "rows", "cases") and payload["study"] == WIRE_STUDY
            and type(payload["cases"]) is list and len(payload["cases"]) == CASES,
            "native propagation requires the complete source-committed blinded study")
    original, site_map = [], {}
    for case in payload["cases"]:
        require(type(case) is dict and "late_sites" in case and prior.identity(case.get("id")),
                "missing separately nominated physical sites")
        old_case = {key: value for key, value in case.items() if key != "late_sites"}
        original.append(old_case)
        site_map[case["id"]] = case["late_sites"]
    native = prior.validate_wire({"study": prior.STUDY, "rows": payload["rows"], "cases": original})
    result = []
    for case in native:
        sites = site_map[case.id]
        require(prior.exact(sites, *SITES) and all(prior.index(value) for value in sites.values())
                and sites[SITES[0]] == case.readout and case.preoption < sites[SITES[1]] < case.prefix_start
                and sites[SITES[1]] + 1 + len(prior.CHAT) == case.prefix_start,
                "the readout colon and final fixed menu token do not precede the same exact suffix")
        require(all(tuple(tokens[sites[SITES[1]] + 1: case.prefix_start]) == prior.CHAT
                    and tuple(tokens[case.prefix_start:]) == prior.PREFIX for tokens in case.views.values()),
                "the pinned assistant chat and answer-prefix words shifted")
        require(all(case.views[edge.left][sites[SITES[1]]:] == case.views[edge.right][sites[SITES[1]]:]
                    for edge in case.edges), "one paired donor and host do not share the late menu words")
        result.append(Case(case, sites.copy()))
    return tuple(result)


def shard_cases(cases, shard_index):
    require(type(shard_index) is int and shard_index in SHARDS and len(cases) == CASES,
            "expected three balanced deterministic propagation shards")
    groups = defaultdict(list)
    for case in sorted(cases, key=lambda item: item.id):
        groups[case.native.target_row].append(case)
    require(set(groups) == set(range(4)) and all(len(group) == 6 for group in groups.values())
            and len({case.id for case in cases}) == CASES, "the four source strata or opaque county IDs changed")
    selected = [case for i in range(4) for case in groups[i][2*shard_index:2*shard_index+2]]
    return tuple(sorted(selected, key=lambda item: item.id))


def support_cases(shard):
    ordered = sorted(shard, key=lambda case: (case.width, case.id))
    require(len(ordered) == 8 and ordered[0].id != ordered[-1].id, "the shortest and longest supports must be distinct")
    return frozenset((ordered[0].id, ordered[-1].id)), [ordered[0].width, ordered[-1].width]
