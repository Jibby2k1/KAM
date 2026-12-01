#!/usr/bin/env python3
"""Aggregate-only feasibility from signed Debian development catalogs."""

import argparse
import ast
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import file_digest, sha256
from itertools import combinations
import json
import lzma
from pathlib import Path
import re
import shlex
import unicodedata
from urllib.parse import urlsplit


PLAN_DIGEST = "7e29de993b2cef2bace95919c6e4e6fb5dc4ac2cb5707e84a9fbe44a71644119"
PACKAGES = "main/binary-amd64/Packages.xz"
SOURCES = "main/source/Sources.xz"
CODES = ("sid", "trixie")
KEY_FIELDS = {b"Package", b"Architecture", b"Version", b"Source", b"Description", b"Provides"}
PACKAGE_NAME = rb"[a-z0-9][a-z0-9+.-]+"
PROVIDES = re.compile(rb"(" + PACKAGE_NAME + rb")(?:[ \t]*\([ \t]*=[ \t]*([^\s()]+)[ \t]*\))?")
DIRECT_FIELD = re.compile(rb"^(Package|Architecture):[ \t]([^\r\n]+)$", re.M)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def checked_json(path, expected):
    data = path.read_bytes()
    assert sha256(data).hexdigest() == expected
    return json.loads(data)


@dataclass(frozen=True)
class Binary:
    version: str
    source: str
    source_version: str
    synopsis: bytes
    provides: frozenset


@dataclass(frozen=True)
class Catalog:
    any_names: set
    arch_all: set
    actual_names: set
    typed: dict
    synopsis: dict
    providers: dict
    literal_providers: dict
    any_arch_provides: set
    source_keys: set


@dataclass(frozen=True)
class Row:
    lane: str
    block: int
    cue: tuple
    exact_cue: tuple
    packages: tuple
    sources: tuple
    families: tuple


def import_selected(path, expected, names, assignments=()):
    raw = path.read_bytes()
    assert sha256(raw).hexdigest() == expected
    physical = ast.parse(raw)
    nodes = [node for node in physical.body if (
        isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names or
        isinstance(node, ast.Assign) and len(node.targets) == 1 and
        isinstance(node.targets[0], ast.Name) and node.targets[0].id in assignments)]
    assert len(nodes) == len(names) + len(assignments)
    namespace = {"re": re, "shlex": shlex, "urlsplit": urlsplit, "unicodedata": unicodedata}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "<pinned reference functions>", "exec"), namespace)
    return [namespace[key] for key in names]


def authenticated_layout(cache, repo, protocol):
    receipt_file = repo / "results/general_benchmarks_evidence_loss/ld-debian-snapshot-main-source-expansion.json"
    public_receipt = checked_json(receipt_file, protocol["public_source_receipt_sha256"])
    evidence = public_receipt["immutable_evidence_sha256"]
    assert protocol["fetch_ledger_sha256"] == evidence["bounded-fetch-ledger.json"]
    assert protocol["signed_budget_sha256"] == evidence["signed-budget.json"]
    plan = checked_json(cache / "plan.json", protocol["catalog_plan_sha256"])
    signed = checked_json(cache / "snapshots/signed-budget.json", protocol["signed_budget_sha256"])
    ledger = checked_json(cache / "bounded-fetch-ledger.json", protocol["fetch_ledger_sha256"])
    assert signed["plan_sha256"] == protocol["catalog_plan_sha256"] and signed["budget_passed"]
    assert ledger["signed_budget_sha256"] == protocol["signed_budget_sha256"]
    assert set(plan["codenames"]) == set(CODES) and plan["architectures"] == ["amd64"] and plan["component"] == "main"
    days = tuple(plan["plan_time_groups"]["development"])
    assert len(days) == len(set(days)) == 5
    assert set(days).isdisjoint(plan["plan_time_groups"]["fit"] + plan["plan_time_groups"]["evaluation"])
    releases = [row for row in signed["releases"] if row["requested_import"] in days and row["codename"] in CODES]
    by_release = {(r["requested_import"],r["codename"]): r for r in releases}
    assert len(releases) == len(by_release) == 10
    assert all(by_release[d,"sid"]["effective_import"] == by_release[d,"trixie"]["effective_import"] for d in days)
    assert len({by_release[d,"sid"]["effective_import"] for d in days}) == len(days)
    assert all(by_release[d,"sid"]["inrelease_sha256"] != by_release[d,"trixie"]["inrelease_sha256"] for d in days)
    pins = {}
    for date in days:
        for code in CODES:
            release = by_release[date,code]
            assert release["signers"] and set(release["indexes"]) == {PACKAGES, SOURCES}
            for kind in (PACKAGES, SOURCES):
                pin = release["indexes"][kind]
                fingerprint = pin["sha256"]
                assert ledger["verified"][fingerprint]["ok"]
                path = cache / "indexes" / f"{fingerprint}.xz"
                if fingerprint not in pins:
                    assert path.stat().st_size == pin["bytes"] and digest(path) == fingerprint
                    pins[fingerprint] = path
    return days, by_release, pins


def source_rows(path, components):
    sources, record = set(), {}

    def end_stanza():
        sources.add((record["Package"], record["Version"]))
        components.add(record["Package"], record)
        record.clear()

    with lzma.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            if line == "\n":
                if record:
                    end_stanza()
            elif line[0] not in " \t":
                field, data = line.split(":", 1)
                if field in {"Package", "Version", "Homepage"} or field.startswith("Vcs-"):
                    assert field not in record
                    record[field] = data.strip()
    if record:
        end_stanza()
    return sources


def read_binary(path, source_keys, exact_source, lexical_tokens):
    with lzma.open(path, "rb") as stream:
        raw = stream.read()
    names, actual, all_arch, any_arch_provides = set(), set(), set(), set()
    raw_projection = defaultdict(set)
    raw_synopses, providers, literal_providers = defaultdict(set), defaultdict(set), defaultdict(set)
    direct_names, direct_actual = set(), set()
    for paragraph in raw.split(b"\n\n"):
        if not paragraph.strip():
            continue
        fields = {}
        for line in paragraph.splitlines():
            if line[:1] in {b"", b" ", b"\t"}:
                continue
            field, _, value = line.partition(b":")
            if field in KEY_FIELDS:
                assert field not in fields
                fields[field] = value.strip() if field != b"Description" else value.lstrip(b" \t")
        assert {b"Package", b"Architecture", b"Version"} <= fields.keys()
        name = fields[b"Package"].decode("ascii")
        arch = fields[b"Architecture"]
        version = fields[b"Version"].decode("ascii")
        assert re.fullmatch(PACKAGE_NAME, fields[b"Package"])
        names.add(name)
        if arch == b"all":
            all_arch.add(name)
        membership = set()
        if b"Provides" in fields:
            for item in fields[b"Provides"].split(b","):
                found = PROVIDES.fullmatch(item.strip())
                assert found is not None
                alias, claimed_version = found.groups()
                cue = alias.decode("ascii")
                any_arch_provides.add(cue)
                membership.add((cue, claimed_version))
        if arch == b"amd64":
            actual.add(name)
            synopsis = fields.get(b"Description", b"")
            source, source_version = exact_source({"Package": name, "Version": version, "Source": fields.get(b"Source", fields[b"Package"]).decode("ascii")})
            row = Binary(version, source, source_version, synopsis, frozenset(membership))
            raw_projection[name].add(row)
            if synopsis:
                cue = lexical_tokens(synopsis)
                if cue:
                    raw_synopses[cue].add(name)
            for cue, claimed_version in membership:
                providers[cue].add(name)
                if claimed_version is None:
                    literal_providers[cue].add(name)
        direct = dict(DIRECT_FIELD.findall(paragraph))
        direct_name = direct[b"Package"].strip().decode("ascii")
        direct_names.add(direct_name)
        if direct[b"Architecture"].strip() == b"amd64":
            direct_actual.add(direct_name)
    assert direct_names == names and direct_actual == actual
    assert raw_projection.keys() == actual
    typed = {}
    for name, rows in raw_projection.items():
        if len(rows) == 1:
            binary, = rows
            if (binary.source, binary.source_version) in source_keys:
                typed[name] = binary
    return Catalog(names, all_arch, actual, typed, dict(raw_synopses), dict(providers), dict(literal_providers), any_arch_provides, source_keys)


def load_catalogs(days, by_release, pins, grouping, exact_source, lexical_tokens):
    source_cache, binary_cache = {}, {}
    records = {}
    for day in days:
        for code in CODES:
            index = by_release[day,code]["indexes"]
            source_id = index[SOURCES]["sha256"]
            if source_id not in source_cache:
                source_cache[source_id] = source_rows(pins[source_id], grouping)
            binary_id = index[PACKAGES]["sha256"]
            if (binary_id, source_id) not in binary_cache:
                binary_cache[binary_id,source_id] = read_binary(pins[binary_id], source_cache[source_id], exact_source, lexical_tokens)
            records[day,code] = binary_cache[binary_id,source_id]
    return records


def classify(block, primary, alternate, grouping, lexical_tokens, subsequence):
    left, right = primary
    alt_l, alt_r = alternate
    stable = {name for name in left.typed.keys() & right.typed.keys() if left.typed[name].source == right.typed[name].source}
    retrieved = {phase: {grade: [] for grade in ("core", "strict")} for phase in
                 ("duplicate_synopsis", "provides_collision", "alternate_typed_absence")}
    stats = defaultdict(Counter)

    def row(lane, cue, owners, literal=None):
        owners = tuple(sorted(owners))
        names = tuple(sorted({left.typed[p].source for p in owners}))
        families = tuple(sorted({grouping.find(source) for source in names}))
        return Row(lane, block, cue, cue if literal is None else (literal,), owners, names, families)

    def versions_change(owners):
        return any(left.typed[owner].version != right.typed[owner].version for owner in owners)

    def different_versions_both(owners):
        return all(len({date.typed[owner].version for owner in owners}) > 1 for date in primary)

    def version_leak(text, owners):
        return any(item.casefold() in text for date in primary for owner in owners
                   for binary in (date.typed[owner],) for item in (binary.version, binary.source_version))

    def synopsis_candidate(cue, owners):
        literals = (unicodedata.normalize("NFKC", date.typed[owner].synopsis.decode("utf-8")).casefold()
                    for date in primary for owner in owners)
        if len(cue) < 4 or any(version_leak(literal, owners) for literal in literals):
            return False
        names = {owner for owner in owners} | {left.typed[owner].source for owner in owners}
        return not any(subsequence(cue, lexical_tokens(name.encode("ascii"))) for name in names)

    def provides_candidate(cue, owners):
        names = {owner for owner in owners} | {left.typed[owner].source for owner in owners}
        return (cue not in left.any_names and cue not in right.any_names and
                not any(name in cue for name in names) and not version_leak(cue, owners))

    lane = "duplicate_synopsis"
    for cue, owners in left.synopsis.items():
        if len(owners) < 2 or owners != right.synopsis.get(cue):
            continue
        stats[lane]["stable_raw_duplicate_owner_sets"] += 1
        if not owners <= stable or not all(left.typed[p].synopsis == right.typed[p].synopsis for p in owners):
            continue
        joined = row(lane, cue, owners)
        stats[lane]["both_date_typed_owner_sets"] += 1
        if len(joined.families) < 2:
            continue
        retrieved[lane]["core"].append(joined)
        version_split = different_versions_both(owners)
        version_edit = versions_change(owners)
        stats[lane]["core_distinct_Versions_on_both_dates"] += version_split
        stats[lane]["core_any_genuine_version_change"] += version_edit
        if len(owners) == 2 and version_split and version_edit and synopsis_candidate(cue, owners):
            retrieved[lane]["strict"].append(joined)

    lane = "provides_collision"
    for cue, owners in left.literal_providers.items():
        if len(owners) >= 2 and owners == right.literal_providers.get(cue) and owners <= stable:
            if len(row(lane, lexical_tokens(cue.encode("ascii")), owners).families) >= 2:
                stats[lane]["standalone_stable_literal_unversioned_collision_cues"] += 1
    for cue, owners in left.providers.items():
        if len(owners) < 2 or owners != right.providers.get(cue):
            continue
        stats[lane]["same_raw_provides_member_set_both_dates"] += 1
        if not owners <= stable:
            continue
        joined = row(lane, lexical_tokens(cue.encode("ascii")), owners, cue)
        stats[lane]["both_date_typed_member_sets"] += 1
        if len(joined.families) < 2:
            continue
        retrieved[lane]["core"].append(joined)
        literal = owners == left.literal_providers.get(cue) == right.literal_providers.get(cue)
        stats[lane]["core_all_members_declared_unversioned_on_both_dates"] += literal
        stats[lane]["core_also_concrete_name_on_either_date"] += cue in left.any_names or cue in right.any_names
        version_split = different_versions_both(owners)
        version_edit = versions_change(owners)
        stats[lane]["core_distinct_Versions_on_both_dates"] += version_split
        stats[lane]["core_any_genuine_version_change"] += version_edit
        if len(owners) == 2 and version_split and version_edit and provides_candidate(cue, owners):
            retrieved[lane]["strict"].append(joined)
            stats[lane]["strict_two_literal_unversioned_declarations_on_both_dates"] += literal

    lane = "alternate_typed_absence"
    alt_amd64 = alt_l.actual_names | alt_r.actual_names
    alt_any = alt_l.any_names | alt_r.any_names
    alt_all = alt_l.arch_all | alt_r.arch_all
    alt_virtual = alt_l.any_arch_provides | alt_r.any_arch_provides
    alt_families = {grouping.find(source) for date in alternate for source, _ in date.source_keys}
    stats[lane]["stable_present_sid_addresses"] = len(stable)
    stats[lane]["alt_exact_typed_present_both_dates_positive_control"] = sum(
        (name in alt_l.typed and name in alt_r.typed and alt_l.typed[name].source == alt_r.typed[name].source and
         grouping.find(left.typed[name].source) == grouping.find(alt_l.typed[name].source)) for name in stable)
    stats[lane]["raw_alt_amd64_present_either_date_excluded"] = len(stable & alt_amd64)
    for name in stable - alt_amd64:
        built = row(lane, lexical_tokens(name.encode("ascii")), (name,), name)
        retrieved[lane]["core"].append(built)
        stats[lane]["core_also_Architecture_all_in_alt_either_date"] += name in alt_all
        stats[lane]["core_in_alt_Provides_either_date_any_index_arch"] += name in alt_virtual
        stats[lane]["core_same_group_in_alt_Sources_either_date"] += built.families[0] in alt_families
        if name not in alt_any and name not in alt_virtual and versions_change((name,)):
            retrieved[lane]["strict"].append(built)
            stats[lane]["strict_family_absent_from_both_alt_Source_indexes"] += built.families[0] not in alt_families
    assert len(retrieved[lane]["core"]) + stats[lane]["raw_alt_amd64_present_either_date_excluded"] == len(stable)
    return retrieved, stats


def attribute_reuse(rows, field):
    observed = defaultdict(set)
    for r in rows:
        for member in (getattr(r,field),) if field in {"cue", "exact_cue"} else getattr(r,field):
            observed[member].add(r.block)
    return {"distinct": len(observed), "block_count_histogram": dict(sorted(Counter(map(len,observed.values())).items()))}


def dependencies(rows, capture_edges, use_captures):
    parents = list(range(len(rows)))

    def root(index):
        while index != parents[index]:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    owners = {}
    for index, r in enumerate(rows):
        entities = [("cue", r.cue)] + [("package", p) for p in r.packages] + [("group", g) for g in r.families]
        if use_captures:
            entities.extend(("capture", day) for day in capture_edges[r.block])
        for key in entities:
            found = owners.setdefault(key, index)
            parents[root(index)] = root(found)
    clusters = Counter(root(index) for index in range(len(rows)))
    return {"connected_components": len(clusters), "largest_row_count": max(clusters.values(), default=0)}


def summarize(rows, capture_edges):
    blocks = Counter(r.block for r in rows)
    return {"rows": len(rows), "per_block": [blocks[i] for i in range(len(capture_edges))],
            "cue": attribute_reuse(rows, "exact_cue"), "normalized_cue": attribute_reuse(rows, "cue"),
            "binary_package": attribute_reuse(rows, "packages"),
            "exact_source_name": attribute_reuse(rows, "sources"), "coalesced_family": attribute_reuse(rows, "families"),
            "role_only_dependency": dependencies(rows, capture_edges, False),
            "role_and_shared_capture_dependency": dependencies(rows, capture_edges, True)}


def witness(families, capture_edges):
    def priority(row, incidence):
        private = json.dumps([row.lane, row.block, row.exact_cue, row.packages], ensure_ascii=True, separators=(",", ":")).encode()
        return (sum(incidence[g] for g in row.families), sha256(private).digest(), row.cue, row.packages)

    reports = []
    for a, b in combinations(range(len(capture_edges)), 2):
        if set(capture_edges[a]) & set(capture_edges[b]):
            continue
        cells = {(block, lane): [row for row in full["strict"] if row.block == block]
                 for block in (a,b) for lane, full in families.items()}
        all_rows = [row for cell in cells.values() for row in cell]
        incidence = Counter(g for row in all_rows for g in row.families)
        order = sorted(cells, key=lambda cell: (len(cells[cell]), cell[1], cell[0]))
        remaining = {cell: iter(sorted(rows, key=lambda row: priority(row, incidence))) for cell,rows in cells.items()}
        used_cues, used_packages, used_groups = set(), set(), set()
        chosen = defaultdict(list)
        for _ in range(12):
            for cell in order:
                for row in remaining[cell]:
                    if row.cue not in used_cues and not used_packages.intersection(row.packages) and not used_groups.intersection(row.families):
                        chosen[cell].append(row)
                        used_cues.add(row.cue)
                        used_packages.update(row.packages)
                        used_groups.update(row.families)
                        break
        rows = [row for group in chosen.values() for row in group]
        assert len(rows) == len(used_cues)
        assert sum(len(row.packages) for row in rows) == len(used_packages)
        assert sum(len(row.families) for row in rows) == len(used_groups)
        balance = min(len(chosen[cell]) for cell in order)
        reports.append({"blocks": [a,b], "minimum_per_block_class_cell": balance, "total": len(rows),
                        "verified_distinct_cues": len(used_cues), "verified_distinct_packages": len(used_packages),
                        "verified_distinct_coalesced_families": len(used_groups),
                        "per_class": {lane: [len(chosen[block,lane]) for block in (a,b)] for lane in families},
                        "per_class_group_count_upper_bound_across_pair": {
                            lane: len({group for block in (a,b) for row in cells[block,lane] for group in row.families}) //
                            (1 if lane == "alternate_typed_absence" else 2) for lane in families}})
    assert len(reports) == 3
    best = max(range(len(reports)), key=lambda i: (reports[i]["minimum_per_block_class_cell"], reports[i]["total"], -i))
    return {"all_disjoint_capture_pairs": reports, "best_pair_index": best,
            "prospective_development_capacity_gate": reports[best]["minimum_per_block_class_cell"] == 12}


def main(args):
    protocol = checked_json(Path(__file__).parent / "protocol.json", PLAN_DIGEST)
    identity = args.repo / "scripts/replay_inputs/debian_snapshot_audit/archive/pilot/audit.py"
    roster = args.repo / "scripts/replay_inputs/debian_synopsis_roster/roster_synopsis.py"
    Grouping, exact_source, _ = import_selected(identity, protocol["coalescing_source_sha256"],
                                                ("Components", "exact_source", "project_identity"))
    lexical_tokens, subsequence = import_selected(roster, protocol["prior_normalization_source_sha256"],
                                                   ("lexical_tokens", "subsequence"), ("WORDS",))
    days, releases, raw_pins = authenticated_layout(args.catalogs, args.repo, protocol)
    grouping = Grouping()
    catalogs = load_catalogs(days, releases, raw_pins, grouping, exact_source, lexical_tokens)
    pairs = list(zip(days, days[1:]))
    captures = [(releases[left,"sid"]["effective_import"], releases[right,"sid"]["effective_import"]) for left,right in pairs]
    timelines = defaultdict(lambda: defaultdict(list))
    classes = {}
    for block, (left,right) in enumerate(pairs):
        (retrieved, counts) = classify(block, (catalogs[left,"sid"],catalogs[right,"sid"]),
                                       (catalogs[left,"trixie"],catalogs[right,"trixie"]), grouping, lexical_tokens, subsequence)
        for lane, grades in retrieved.items():
            for grade, rows in grades.items():
                timelines[lane][grade].extend(rows)
            classes.setdefault(lane,{"supporting_flags_per_block": []})["supporting_flags_per_block"].append(dict(counts[lane]))
    assert sorted(classes) == sorted(protocol["classes"])
    for lane, grades in timelines.items():
        for grade, rows in grades.items():
            classes[lane][grade] = summarize(rows, captures)
    intersections = {}
    for grade in ("core", "strict"):
        groups = {lane: {group for row in grades[grade] for group in row.families} for lane, grades in timelines.items()}
        intersections[grade] = {f"{a}__{b}": len(groups[a] & groups[b]) for a,b in combinations(groups,2)}
    catalog_counts = {code: {"effective_archive_captures": len({releases[d,code]["effective_import"] for d in days}),
                             "distinct_signatures": len({releases[d,code]["inrelease_sha256"] for d in days}),
                             "distinct_binary_archive_bytes": len({releases[d,code]["indexes"][PACKAGES]["sha256"] for d in days}),
                             "distinct_source_archive_bytes": len({releases[d,code]["indexes"][SOURCES]["sha256"] for d in days}),
                             "raw_amd64_addresses_per_capture": [len(catalogs[d,code].actual_names) for d in days],
                             "unique_typed_addresses_per_capture": [len(catalogs[d,code].typed) for d in days]}
                      for code in CODES}
    outcome = {"protocol": protocol["protocol"], "protocol_sha256": PLAN_DIGEST, "source_sha256": digest(Path(__file__)),
               "signed_budget_sha256": protocol["signed_budget_sha256"], "fetch_ledger_sha256": protocol["fetch_ledger_sha256"],
               "development_only": True, "fit_or_evaluation_indexes_opened": 0, "new_downloads": 0,
               "selected_index_files_digest_verified": len(raw_pins), "binary_presence_rechecked_with_independent_parser": True,
               "catalogs": catalog_counts, "per_class": classes, "cross_class_coalesced_family_overlap": intersections,
               "strict_joint_dependency": dependencies([r for g in timelines.values() for r in g["strict"]], captures, True),
               "witness": witness(timelines, captures), "future_independent_evaluation_roster_certified": False}
    with args.output.open("x") as out:
        out.write(json.dumps(outcome, indent=2, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("catalogs", "repo", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    if not __debug__:
        parser.error("the audit requires active assertions")
    main(parser.parse_args())
