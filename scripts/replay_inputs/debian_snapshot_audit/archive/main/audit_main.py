"""Source-only qualification for capacity, exact versions and paired archive controls."""

import argparse
from collections import Counter, defaultdict, deque
from functools import lru_cache
import gzip
from hashlib import sha256
import json
import lzma
from pathlib import Path
import re
import sys

from fetch_release import PLAN, PLAN_SHA256, ROOT, WORK
from fetch_indexes import CACHE, LEDGER, file_hash

PILOT = Path("/private/tmp/kam-debian-revision-pilot")
sys.path.insert(0, str(PILOT))
from audit import Components, exact_source, match_shams, views

PROJECTED = ROOT / "projections"
NEEDED = {"Package", "Version", "Architecture", "Source", "Homepage"}
DIRECT = re.compile(r"(?m)^(?:$|(Package|Version|Architecture): ([^\n]+)$)")
ARCH = PLAN["architectures"][0]
TARGET_CODE = PLAN["target_codename"]
CONTROL_CODE = next(code for code in PLAN["codenames"] if code != TARGET_CODE)


def limited_paragraphs(lines):
    stanza = {}
    for line in lines:
        if line in {"\n", "\r\n"}:
            if stanza:
                yield stanza
                stanza = {}
        elif line[0] not in {" ", "\t"}:
            name, value = line.split(":", 1)
            if name in NEEDED or name.startswith("Vcs-"):
                assert name not in stanza
                stanza[name] = value.strip()
    if stanza:
        yield stanza


def independent_versions(raw):
    values = defaultdict(set)
    record = {}
    for match in DIRECT.finditer(raw):
        field, value = match.groups()
        if field:
            assert field not in record
            record[field] = value
        else:
            if record.get("Architecture") == ARCH:
                values[record["Package"]].add(record["Version"])
            record = {}
    if record.get("Architecture") == ARCH:
        values[record["Package"]].add(record["Version"])
    return values


def write_gzip(path, object):
    staging = path.with_suffix(".part")
    with gzip.open(staging, "wt", encoding="utf-8", compresslevel=3) as compressed:
        json.dump(object, compressed, separators=(",", ":"), allow_nan=False)
    staging.replace(path)


def project(digest, software_source, signed):
    raw = CACHE / f"{digest}.xz"
    assert raw.stat().st_size == signed["bytes"] and file_hash(raw) == digest
    kind = "sources" if software_source else "packages"
    path = PROJECTED / f"{digest}.{kind}.json.gz"
    if path.exists():
        return
    if software_source:
        with lzma.open(raw, "rt", encoding="utf-8") as data:
            source = list(limited_paragraphs(data))
        write_gzip(path, source)
        return
    changes = defaultdict(set)
    with lzma.open(raw, "rt", encoding="utf-8") as data:
        for record in limited_paragraphs(data):
            if record["Architecture"] == ARCH:
                version = record["Version"]
                changes[record["Package"]].add((version, *exact_source(record)))
    with lzma.open(raw, "rt", encoding="utf-8") as data:
        verify = independent_versions(data.read())
    assert changes.keys() == verify.keys()
    assert all({row[0] for row in tuples} == verify[package] for package, tuples in changes.items())
    counts = {"compared_binary_keys": len(changes),
              "ambiguous_package_version_or_source_keys": sum(len(values) != 1 for values in changes.values())}
    rows = [(package, *next(iter(values)), next(iter(verify[package])))
            for package, values in sorted(changes.items()) if len(values) == 1]
    write_gzip(path, {"counts": counts, "rows": rows})


@lru_cache(maxsize=6)
def load_projection(digest, kind):
    with gzip.open(PROJECTED / f"{digest}.{kind}.json.gz", "rt", encoding="utf-8") as compressed:
        return json.load(compressed)


def read_budget(early):
    path = WORK / "signed-budget.json"
    manifest = json.loads(path.read_bytes())
    assert manifest["plan_sha256"] == PLAN_SHA256 and manifest["budget_passed"]
    ledger = json.loads(LEDGER.read_bytes())
    assert ledger["signed_budget_sha256"] == file_hash(path)
    assert ledger["reserved_transfer_bytes"] <= PLAN["budget"]["max_compressed_bytes"]
    phases = PLAN["plan_time_groups"]
    if early:
        phases = {"evaluation": phases["evaluation"][:PLAN["early_chunk"]["evaluation_first_snapshots"]]}
    captures = {d for group in phases.values() for d in group}
    releases = [r for r in manifest["releases"] if r["requested_import"] in captures]
    pins = {}
    for release in releases:
        for index, record in release["indexes"].items():
            pins[record["sha256"]] = ("/Sources" in index, record)
    assert set(pins) <= set(ledger["verified"])
    PROJECTED.mkdir(exist_ok=True)
    for digest, (software_source, signed) in sorted(pins.items()):
        project(digest, software_source, signed)
    return releases, pins, phases, ledger


class Indexes:
    def __init__(self, releases):
        self.releases = {(row["requested_import"], row["codename"]): row for row in releases}
        self.components = Components()
        source_pins = set()
        for row in releases:
            source_pins.add(row["indexes"]["main/source/Sources.xz"]["sha256"])
        for digest in sorted(source_pins):
            for row in load_projection(digest, "sources"):
                self.components.add(row["Package"], row)

    @lru_cache(maxsize=3)
    def state(self, capture):
        first, second = {}, {}
        counts = Counter()
        for code in PLAN["codenames"]:
            release = self.releases[capture, code]
            paths = release["indexes"]
            sources = {(record["Package"], record["Version"]) for record in
                       load_projection(paths["main/source/Sources.xz"]["sha256"], "sources")}
            binaries = load_projection(paths["main/binary-amd64/Packages.xz"]["sha256"], "packages")
            counts.update(binaries["counts"])
            for package, version, source, source_version, verified in binaries["rows"]:
                assert verified == version
                if (source, source_version) not in sources:
                    counts["no_exact_corresponding_source_excluded"] += 1
                    continue
                key = package, code, ARCH
                first[key], second[key] = (version, source), verified
                counts["admitted_unique_binary_keys"] += 1
        assert sum(counts[key] for key in (
            "admitted_unique_binary_keys", "no_exact_corresponding_source_excluded",
            "ambiguous_package_version_or_source_keys",
        )) == counts["compared_binary_keys"]
        return first, second, counts


def changes_for(before, after, candidates_seen, grouping):
    edits, pairs, optimistic = {}, {}, False
    for key, (old, source) in before.items():
        if key[1] != TARGET_CODE or key not in after or after[key][1] != source or after[key][0] == old:
            continue
        group = grouping.find(source)
        edits[key] = group
        control = key[0], CONTROL_CODE, key[2]
        if key in candidates_seen or control not in before or before[control] != after.get(control):
            continue
        if before[control][0] in {old, after[key][0]}:
            continue
        optimistic = True
        if grouping.find(before[control][1]) != group:
            continue
        pairs[key] = {"source_group": group, "source": source, "control": control}
        candidates_seen.add(key)
    return edits, pairs, optimistic and len(edits) > 1


def group_shams(candidates, donors):
    """Maximum one-to-one matching for graph edges between unequal group IDs."""
    pools = defaultdict(deque)
    for key, group in sorted(donors.items()):
        pools[group].append(key)
    picked = {}
    for key in sorted(candidates):
        own = candidates[key]["source_group"]
        # Prefer the largest remaining source pool to minimize later swaps.
        others = [group for group, values in pools.items() if group != own and values]
        if others:
            choice = min(others, key=lambda group: (-len(pools[group]), group))
            picked[key] = pools[choice].popleft()
            continue
        if not pools[own]:
            continue
        # The only unused donors have this key's group. Exchange with a matched
        # key from another group that holds a donor from outside this group.
        swap = next((other for other, donor in picked.items()
                     if candidates[other]["source_group"] != own and donors[donor] != own), None)
        if swap is not None:
            picked[key], picked[swap] = picked[swap], pools[own].popleft()
    assert len(set(picked.values())) == len(picked)
    assert all(candidates[key]["source_group"] != donors[donor] for key, donor in picked.items())
    # An unmatched target subset of one group can only use donors outside it.
    # A subset spanning two groups has all donors as neighbors.
    target_counts = Counter(row["source_group"] for row in candidates.values())
    donor_counts = Counter(donors.values())
    deficiency = max([0, len(candidates) - len(donors)] + [
        size - (len(donors) - donor_counts[group]) for group, size in target_counts.items()
    ])
    assert len(picked) == len(candidates) - deficiency
    return picked


def compact_views(indexes, left, right, key, control, donor, stable_rows):
    source, prior, _ = indexes.state(left)
    _, next_rows, _ = indexes.state(right)
    necessary = {key, control, donor}
    tail = [addr for addr in stable_rows if addr not in necessary][:32]
    assert len(tail) == 32
    keys = set(tail) | necessary
    slim_primary = {addr: source[addr] for addr in keys}
    slim_direct = {left: {addr: prior[addr] for addr in keys}, right: {addr: next_rows[addr] for addr in keys}}
    return views(key, control, donor, {left: slim_primary}, slim_direct, left, right, PLAN["component"])


def qualify(indexes, phases):
    already_reserved = set()
    grouping = indexes.components
    output = {}
    seen_clocks = set()
    clock_sum = Counter()
    for phase, captures in reversed(tuple(phases.items())):
        counts = Counter()
        seen, target_families, donor_families, potential_families = set(), set(), set(), set()
        for left, right in zip(captures, captures[1:]):
            first, first_oracle, left_counts = indexes.state(left)
            second, second_oracle, right_counts = indexes.state(right)
            for capture, block_counts in ((left, left_counts), (right, right_counts)):
                if capture not in seen_clocks:
                    seen_clocks.add(capture)
                    clock_sum.update(block_counts)
            changes, pairs, optimistic = changes_for(first, second, seen, grouping)
            pool = {key: group for key, group in changes.items() if group not in already_reserved}
            active = {key: row for key, row in pairs.items() if row["source_group"] not in already_reserved}
            matches = group_shams(active, pool)
            if len(active) <= 20 and len(pool) <= 40:
                assert len(matches) == len(match_shams(active, pool))
            counts["revised_target_address_blocks"] += len(changes)
            counts["distinct_eligible_primary_addresses"] += len(pairs)
            counts["after_group_exclusion_addresses"] += len(active)
            counts["matched_sham_target_addresses"] += len(matches)
            counts["sampled_blocks_with_matched_shams"] += bool(matches)
            counts["optimistic_sampled_blocks_with_potential_pairing"] += optimistic
            potential_families.update(row["source_group"] for row in active.values())
            target_families.update(active[key]["source_group"] for key in matches)
            donor_families.update(pool[key] for key in matches.values())
            if matches:
                stable = sorted(addr for addr, version in first_oracle.items()
                                if second_oracle.get(addr) == version
                                and grouping.find(first[addr][1]) not in already_reserved)
                # 35 rows suffice to select 32 stable rows after excluding up to three case keys.
                stable = stable[:35]
                for key, donor in matches.items():
                    counts["independent_same_visible_input_oracle_views"] += compact_views(
                        indexes, left, right, key, active[key]["control"], donor, stable
                    )
        assert not (target_families | donor_families) & already_reserved
        already_reserved.update(potential_families | donor_families)
        output[phase] = dict(counts, distinct_coalesced_target_groups=len(target_families),
                             distinct_coalesced_sham_groups=len(donor_families),
                             attempted_publication_blocks=len(captures) - 1)
    return output, dict(clock_sum)


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("stage", choices=("early", "full"))
    args = arg.parse_args()
    early = args.stage == "early"
    releases, pins, phases, ledger = read_budget(early)
    indexes = Indexes(releases)
    rows, checked = qualify(indexes, phases)
    receipt = {
        "protocol": PLAN["protocol"] + ("-early-receipt" if early else "-qualification"),
        "plan_sha256": PLAN_SHA256,
        "signed_budget_sha256": file_hash(WORK / "signed-budget.json"),
        "ledger_sha256": file_hash(LEDGER),
        "code_sha256": file_hash(Path(__file__)),
        "archive_indexes_verified_by_sha256": len(pins),
        "compressed_bytes_verified": sum(pin[1]["bytes"] for pin in pins.values()),
        "requested_effective_capture_pairs": len(releases) // 2,
        "total_compared_across_capture_indexes": checked,
        "cohorts": rows,
        "scope": "Archive source-only qualification, with frozen typed latest-known version controls.",
    }
    if early:
        ceiling = rows["evaluation"]["optimistic_sampled_blocks_with_potential_pairing"] + (
            len(PLAN["plan_time_groups"]["evaluation"]) - len(phases["evaluation"])
        )
        receipt["evaluation_block_optimistic_ceiling"] = ceiling
        receipt["early_stop_passed"] = ceiling >= PLAN["minimum_paired_evaluation_blocks"]
    else:
        gates = {phase: row["distinct_coalesced_target_groups"] >= PLAN["minimum_components"][phase]
                 for phase, row in rows.items()}
        gates["evaluation_blocks"] = rows["evaluation"]["sampled_blocks_with_matched_shams"] >= PLAN["minimum_paired_evaluation_blocks"]
        receipt["fixed_source_capacity_gates"] = gates
        receipt["qualified_for_prospective_power_design"] = all(gates.values())
    (ROOT / ("early-qualification.json" if early else "main-qualification.json")).write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
