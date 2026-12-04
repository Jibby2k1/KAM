"""No-I/O Ohio candidate, exact role renderer, and balanced owner selection."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations, permutations, product
from hashlib import sha256
import hmac
import json
import re

from ohio_projection import LOCK_SHA256, Tract, require


STUDY = "kam-census-ohio-tract-binding-engineering-v1"
EVEN = ((0, 1, 2), (1, 2, 0), (2, 0, 1))
ODD = ((0, 2, 1), (1, 0, 2), (2, 1, 0))
ASSIGNMENTS = EVEN + ODD
ORDERS = tuple(permutations(range(3)))
LETTERS = "ABC"
HEADER = "Read the supplied table and answer using A, B, or C.\nGEOID | Persons\n"
QUESTION = "According to the displayed table, how many persons are in tract GEOID "
GEOID = re.compile(r"39[0-9]{9}\Z", re.ASCII)
COUNTY = re.compile(r"39[0-9]{3}\Z", re.ASCII)
ROW = re.compile(r"(39[0-9]{9}) \| ([1-9][0-9]*)\Z", re.ASCII)
MENU = re.compile(r"([ABC])\. ([1-9][0-9]*)\Z", re.ASCII)


@dataclass(frozen=True)
class TupleCandidate:
    carriers: tuple[Tract, Tract, Tract]  # logical 0 is queried
    foil: Tract

    @property
    def county(self):
        return self.carriers[0].county


@dataclass(frozen=True)
class TextView:
    text: str
    value_spans: tuple[tuple[int, int], ...]  # printed position order
    menu_spans: tuple[tuple[int, int], ...]  # letter order
    question_span: tuple[int, int]
    option_start: int
    assignment_index: int
    menu_order: tuple[int, int, int]
    answer_index: int
    foil_position: int


@dataclass(frozen=True)
class Tokenized:
    ids: tuple[int, ...]
    offsets: tuple[tuple[int, int] | None, ...]  # original ASCII user-text coordinates


@dataclass(frozen=True)
class QualifiedView:
    source: TextView
    ids: tuple[int, ...]
    value_words: tuple[tuple[int, int], ...]
    menu_words: tuple[tuple[int, int], ...]
    preoption: int


@dataclass(frozen=True)
class Nominee:
    candidate: TupleCandidate
    positions: dict[int, tuple[QualifiedView, ...]]


@dataclass(frozen=True)
class Selection:
    assigned: tuple[tuple[int, Nominee], ...]
    audit: dict


class GeometryStop(ValueError):
    """Fixed plain reason suitable for aggregate reporting without case data."""


def opaque(key, purpose, *values):
    payload = json.dumps((STUDY, LOCK_SHA256, purpose, *values), ensure_ascii=True,
                         separators=(",", ":"), allow_nan=False).encode("ascii")
    return hmac.digest(key, payload, "sha256").hex()


def validate_candidate(candidate):
    rows = (*candidate.carriers, candidate.foil)
    require(len(rows) == 4 and all(isinstance(row, Tract) for row in rows)
            and len({row.code for row in rows}) == len({row.population for row in rows}) == 4
            and len({row.county for row in rows}) == 1
            and all(GEOID.fullmatch(row.code) and row.county == row.code[:5]
                    and row.geoid == "1400000US" + row.code and row.header_population == row.segment_population > 0
                    for row in rows)
            and len({len(str(row.population)) for row in candidate.carriers}) == 1,
            "tuple has invalid Ohio rows, duplicate population or mixed digit widths")


def independent_read(text):
    lines = text.splitlines()
    require(len(lines) == 10 and "\n".join(lines) == text and "\n".join(lines[:2]) + "\n" == HEADER,
            "unexpected independent source rendering")
    table = {}
    for line in lines[2:6]:
        match = ROW.fullmatch(line)
        require(match is not None and match[1] not in table, "invalid or duplicate displayed GEOID")
        table[match[1]] = int(match[2])
    require(lines[6].startswith(QUESTION) and lines[6].endswith("?"), "unexpected question grammar")
    query = lines[6][len(QUESTION):-1]
    require(query in table, "query GEOID absent from the grammar")
    options = []
    for letter, line in zip(LETTERS, lines[7:], strict=True):
        match = MENU.fullmatch(line)
        require(match is not None and match[1] == letter, "invalid independent menu layout")
        options.append(int(match[2]))
    require(len(set(options)) == 3 and options.count(table[query]) == 1, "typed external reader found an ambiguous answer")
    return table, query, tuple(options), options.index(table[query])


def render_family(candidate, physical_position, key):
    """Build the exact 36 ASCII views for a nominated queried-row position."""
    validate_candidate(candidate)
    require(type(physical_position) is int and 0 <= physical_position < 4, "bad queried position")
    rows = (*candidate.carriers, candidate.foil)
    other_orders = sorted(range(1, 4), key=lambda i: (opaque(key, "nonquery-row-order", rows[i].code), rows[i].code))
    other_orders.insert(physical_position, 0)
    native_populations = tuple(row.population for row in candidate.carriers)
    native = {row.code: row.population for row in rows}
    query = candidate.carriers[0].code
    views = []
    for assignment_index, assignment in enumerate(ASSIGNMENTS):
        values = (*tuple(native_populations[index] for index in assignment), candidate.foil.population)
        content, spans = HEADER, []
        for index in other_orders:
            content += f"{rows[index].code} | "
            start = len(content)
            content += str(values[index])
            spans.append((start, len(content)))
            content += "\n"
        q_begin = len(content)
        content += f"{QUESTION}{query}?\n"
        q_end = len(content)
        for order in ORDERS:
            text, menu = content, []
            for label, index in zip(LETTERS, order, strict=True):
                text += f"{label}. "
                start = len(text)
                text += str(native_populations[index])
                menu.append((start, len(text)))
                if label != LETTERS[-1]:
                    text += "\n"
            result, address, alternatives, answer = independent_read(text)
            require(address == query and answer == order.index(assignment[0])
                    and alternatives == tuple(native_populations[i] for i in order)
                    and tuple(result) == tuple(rows[index].code for index in other_orders)
                    and sorted(result.values()) == sorted(native.values())
                    and result[candidate.foil.code] == candidate.foil.population
                    and candidate.foil.population not in alternatives and (result == native) == (assignment_index == 0),
                    "typed Census label, population multiset, or sole native assignment changed")
            views.append(TextView(text, tuple(spans), tuple(menu), (q_begin, q_end), q_end,
                                  assignment_index, order, answer, other_orders.index(3)))
    require(len(views) == len({view.text for view in views}) == 36, "unexpected or duplicate role views")
    verify_shortcuts(views)
    return tuple(views)


def verify_shortcuts(views):
    """Byte-identical shortcut inputs for conflicting labels at every fixed menu order."""
    for order in ORDERS:
        projected = [view for view in views if view.menu_order == order]
        require(len(projected) == 6 and Counter(view.answer_index for view in projected) == {0:2, 1:2, 2:2},
                "shortcut suite did not preserve all conflicting labels")
        controls = []
        for view in projected:
            question = view.text[slice(*view.question_span)]
            options = view.text[view.option_start:]
            values = [view.text[slice(*span)] for span in view.value_spans]
            hidden = view.text
            for index in reversed(range(4)):
                if index == view.foil_position:
                    continue
                start, end = view.value_spans[index]
                hidden = hidden[:start] + "?"*(end-start) + hidden[end:]
            controls.append((options, question+options, tuple(sorted(values)), hidden))
        require(len(set(controls)) == 1, "a payload-blind shortcut retained information about the assignment")


def payload_words(offsets, span):
    start, stop = span
    words = [(i, offset) for i, offset in enumerate(offsets)
             if offset is not None and start < offset[1] and offset[0] < stop]
    if (not words or words[0][1][0] != start or words[-1][1][1] != stop
            or any(lo < start or hi > stop for _, (lo, hi) in words)
            or any(i2 != i1+1 or second[0] != first[1] for (i1, first), (i2, second) in zip(words, words[1:]))):
        raise GeometryStop("partial_or_noncontiguous_numeric_token")
    return words[0][0], words[-1][0]+1


def qualify_grid(views, codec, *, max_tokens):
    """Check a passed codec's user-coordinate map; caller pins its native wrapper and tokenizer."""
    require(len(views) == 36 and type(codec.bos_id) is int and codec.bos_id >= 0 and len(codec.option_ids) == len(set(codec.option_ids)) == 3
            and all(type(i) is int and i >= 0 for i in codec.option_ids) and max_tokens > 0,
            "invalid owner tokenizer or 36-view shape")
    items = []
    for view in views:
        encoded = codec.encode(view.text)
        ids, offsets = encoded.ids, encoded.offsets
        if not (0 < len(ids) <= max_tokens and ids[0] == codec.bos_id and len(ids) == len(offsets)
                and all(type(i) is int and i >= 0 for i in ids)):
            raise GeometryStop("invalid_or_excessive_token_width")
        if any(offset is not None and not (0 <= offset[0] < offset[1] <= len(view.text)) for offset in offsets):
            raise GeometryStop("invalid_user_token_offsets")
        if codec.user_text(ids) != view.text:
            raise GeometryStop("native_user_text_roundtrip_mismatch")
        value = tuple(payload_words(offsets, span) for span in view.value_spans)
        if len({end-start for i, (start, end) in enumerate(value) if i != view.foil_position}) != 1:
            raise GeometryStop("unequal_participating_bank_widths")
        options = tuple(payload_words(offsets, span) for span in view.menu_spans)
        q0, q1 = view.question_span
        if any(offset is not None and offset[0] < view.option_start < offset[1] for offset in offsets):
            raise GeometryStop("token_crosses_option_boundary")
        question_words = [i for i, offset in enumerate(offsets)
                          if offset is not None and q0 <= offset[0] < offset[1] <= q1]
        if not question_words or max(end for _, end in value) > question_words[-1]:
            raise GeometryStop("missing_preoption_receiver_or_noncausal_bank")
        for letter, token_id in zip(LETTERS, codec.option_ids, strict=True):
            if codec.continuation(view.text, letter) != ids + (token_id,):
                raise GeometryStop("option_continuation_token_mismatch")
        items.append(QualifiedView(view, ids, value, options, question_words[-1]))
    base = items[0]
    baseline_by_assignment = {index: items[index*len(ORDERS)] for index in range(len(ASSIGNMENTS))}
    baseline_by_order = dict(zip(ORDERS, items[:len(ORDERS)], strict=True))
    for item in items:
        view = item.source
        if (len(item.ids), item.value_words, item.menu_words, item.preoption) != (
                len(base.ids), base.value_words, base.menu_words, base.preoption):
            raise GeometryStop("world_or_menu_geometry_drift")
        assignment_anchor = baseline_by_assignment[view.assignment_index]
        if item.ids[:item.preoption+1] != assignment_anchor.ids[:item.preoption+1]:
            raise GeometryStop("menu_reaches_preoption_receiver")
        menu_indices = set().union(*(set(range(start, stop)) for start, stop in item.menu_words))
        if any(before != after and i not in menu_indices
               for i, (before, after) in enumerate(zip(assignment_anchor.ids, item.ids, strict=True))):
            raise GeometryStop("menu_edit_changed_nonpayload_tokens")
        original = baseline_by_order[view.menu_order]
        changed = {i for i, (before, after) in enumerate(zip(original.ids, item.ids, strict=True)) if before != after}
        allowed = set()
        for char_span, (start, end) in zip(view.value_spans, item.value_words, strict=True):
            lo, hi = char_span
            if view.text[lo:hi] != original.source.text[lo:hi]:
                if not changed.intersection(range(start, end)):
                    raise GeometryStop("payload_edit_lost_in_tokenization")
                allowed.update(range(start, end))
        if not changed.issubset(allowed):
            raise GeometryStop("edit_changed_nonpayload_tokens")
    return tuple(items)


def nominees_for_county(rows, key):
    by_width = defaultdict(dict)
    ordered = sorted(rows, key=lambda t: (opaque(key, "tract-priority", t.code), t.code))
    if len({row.population for row in ordered}) < 4:
        return
    for row in ordered:
        by_width[len(str(row.population))].setdefault(row.population, []).append(row)
    for width in sorted(by_width, key=lambda value: (opaque(key, "digit-width-order", rows[0].county, value), value)):
        # Dict insertion order inherits the salted first tract of each population class.
        groups = by_width[width]
        for values in combinations(groups, 3):
            for trio in product(*(groups[value] for value in values)):
                carriers = tuple(sorted(trio, key=lambda row: (opaque(key, "logical-carrier-assignment", row.code), row.code)))
                for foil in ordered:
                    if foil.population not in values:
                        yield TupleCandidate(carriers, foil)


def balanced_assign(nominees, quotas, key):
    """Maximum bipartite assignment onto fixed row-position capacities."""
    require(len(quotas) == 4 and all(type(n) is int and n >= 0 for n in quotas), "invalid position quotas")
    seats = [(pos, seat) for pos, count in enumerate(quotas) for seat in range(count)]
    matching = {}

    def assign(nominee, visited):
        allowed = (seat for seat in seats if seat[0] in nominee.positions and seat not in visited)
        order = sorted(allowed, key=lambda seat: (opaque(key, "position-seat", nominee.candidate.county, seat), seat))
        for seat in order:
            if seat in visited:
                continue
            visited.add(seat)
            previous = matching.get(seat)
            if previous is None or assign(previous, visited):
                matching[seat] = nominee
                return True
        return False

    require(len(nominees) == len({n.candidate.county for n in nominees}), "more than one nominee per Ohio county")
    for nominee in nominees:
        assign(nominee, set())
        if len(matching) == len(seats):
            break
    return tuple((pos, matching[pos, seat]) for pos, seat in seats if (pos, seat) in matching)


def select_ohio(tracts, *, owner_key, codec, candidate_limit, max_tokens,
                county_exclusions=(), tract_exclusions=(), quotas=(6,6,6,6)):
    require(type(owner_key) is bytes and len(owner_key) == 32 and type(candidate_limit) is int and candidate_limit > 0
            and type(max_tokens) is int and max_tokens > 0 and len(quotas) == 4
            and all(type(quota) is int and quota > 0 for quota in quotas), "unsealed Ohio selection settings")
    county_exclusions, tract_exclusions = set(county_exclusions), set(tract_exclusions)
    require(all(COUNTY.fullmatch(code) for code in county_exclusions)
            and all(GEOID.fullmatch(code) for code in tract_exclusions), "reservation keys escaped Ohio tract/county namespace")
    reserved = county_exclusions | {code[:5] for code in tract_exclusions}
    by_county, seen = defaultdict(list), set()
    for row in tracts:
        require(isinstance(row, Tract) and GEOID.fullmatch(row.code) and row.county == row.code[:5]
                and row.geoid == "1400000US"+row.code and row.header_population == row.segment_population >= 0
                and row.code not in seen, "Ohio projection identifier does not match source role")
        seen.add(row.code)
        if row.population > 0:
            by_county[row.county].append(row)
    county_order = sorted(by_county, key=lambda code: (opaque(owner_key, "county-order", code), code))
    nominees, rejected, counts = [], Counter(), Counter()
    for county in county_order:
        if county in reserved:
            counts["reserved_counties"] += 1
            continue
        attempted = 0
        for candidate in nominees_for_county(by_county[county], owner_key):
            if attempted == candidate_limit:
                counts["county_search_cap"] += 1
                break
            attempted += 1
            keep = {}
            for pos in range(4):
                try:
                    keep[pos] = qualify_grid(render_family(candidate, pos, owner_key), codec, max_tokens=max_tokens)
                except GeometryStop as error:
                    rejected[str(error)] += 1
            if keep:
                nominees.append(Nominee(candidate, keep))
                break
        counts["attempted_candidates"] += attempted
        if attempted == 0:
            counts["no_structural_candidate"] += 1
    assigned = balanced_assign(nominees, quotas, owner_key)
    achieved = [sum(pos == position for pos, _ in assigned) for position in range(4)]
    passed = achieved == list(quotas)
    return Selection(assigned if passed else (), {
        "state": "Ohio", "required": sum(quotas), "eligible_counties": len(nominees),
        "preassignment_position_capacity": [sum(pos in n.positions for n in nominees) for pos in range(4)],
        "matched_position_counts": achieved, "selected_families": len(assigned) if passed else 0,
        "owner_key_sha256": sha256(owner_key).hexdigest(), "option_ids": list(codec.option_ids),
        "counts": dict(counts), "geometry_rejections": dict(rejected),
        "source_passed": passed, "model_executed": False,
    })


def role_payload(selection, key, option_ids):
    """Split private worker tokens / geometry from owner source and labels, without writing files."""
    require(selection.audit["source_passed"] and len(selection.assigned) == selection.audit["required"]
            and type(key) is bytes and len(key) == 32 and sha256(key).hexdigest() == selection.audit["owner_key_sha256"]
            and list(option_ids) == selection.audit["option_ids"],
            "balanced Ohio role or tokenizer identifiers are incomplete")
    worker, worker_geometry, owner, source_families = {}, {}, {}, {}
    for position, nominee in selection.assigned:
        candidate = nominee.candidate
        family = opaque(key, "family-handle", candidate.county)
        source_families[family] = {"family": family, "position": position, "county": candidate.county,
                                  "carrier_rows": [vars(row).copy() for row in candidate.carriers],
                                  "foil_row": vars(candidate.foil).copy()}
        for entry in nominee.positions[position]:
            view = entry.source
            identifier = opaque(key, "view-handle", family, view.assignment_index, view.menu_order)
            require(identifier not in owner, "duplicate private role handle")
            worker[identifier] = {"id": identifier, "input_ids": entry.ids}
            worker_geometry[identifier] = {"id": identifier, "width": len(entry.ids),
                                           "preoption": entry.preoption, "value_spans": entry.value_words}
            owner[identifier] = {"id": identifier, "family": family, "position": position,
                                 "assignment_index": view.assignment_index, "menu_order": view.menu_order,
                                 "answer_token_id": option_ids[view.answer_index]}
    order = sorted(owner, key=lambda identifier: opaque(key, "wire-view-order", identifier))
    wire, geometry, orientation = ({"study": STUDY, "rows": [entries[identifier] for identifier in order]}
                                   for entries in (worker, worker_geometry, owner))
    orientation["source_families"] = [source_families[family] for family in sorted(source_families)]
    return wire, geometry, orientation
