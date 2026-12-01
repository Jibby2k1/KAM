"""Qualify signed Debian Snapshot package-version controls with independent oracles."""

from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlsplit
import json
import lzma
import re
import shlex
import sqlite3

from fetch import PLAN, WORK


def paragraphs(text):
    record = {}
    for line in text.splitlines() + [""]:
        if not line:
            if record:
                yield record
                record = {}
        elif not line.startswith((" ", "\t")):
            key, value = line.split(":", 1)
            assert key not in record
            record[key] = value.strip()


def independent_field(stanza, label):
    matches = re.findall(r"^" + re.escape(label) + r":[ \t]+([^\r\n]+)$", stanza, flags=re.M)
    assert len(matches) <= 1
    return matches[0].strip() if matches else None


def exact_source(record):
    mention = record.get("Source", record["Package"])
    match = re.fullmatch(r"([a-z0-9+.-]+)(?: \(([^ ()]+)\))?", mention)
    assert match
    return match[1], match[2] or record["Version"]


def project_identity(field):
    try:
        url = shlex.split(field)[0]
        if "://" not in url:
            match = re.fullmatch(r"(?:[^@]+@)?([a-z0-9.-]+):(.+)", url)
            url = f"ssh://{match[1]}/{match[2]}" if match else url
        parsed = urlsplit(url)
    except (ValueError, IndexError):
        return None
    if not parsed.hostname or parsed.scheme not in {"https", "http", "git", "ssh", "svn"}:
        return None
    path = parsed.path.strip("/")
    if not path or path in {"en", "index.html"}:
        return None
    return parsed.hostname.lower() + "/" + re.sub(r"\.git$", "", path)


class Components:
    def __init__(self):
        self.parents, self.ids = {}, {}

    def find(self, value):
        self.parents.setdefault(value, value)
        while self.parents[value] != value:
            self.parents[value] = self.parents[self.parents[value]]
            value = self.parents[value]
        return value

    def add(self, source_name, record):
        self.find(source_name)
        attributes = [value for key, value in record.items() if key.startswith("Vcs-") and key != "Vcs-Browser"]
        if "Homepage" in record:
            attributes.append(record["Homepage"])
        for value in attributes:
            identity = project_identity(value)
            if identity:
                first = self.ids.setdefault(identity, source_name)
                left, right = sorted((self.find(first), self.find(source_name)))
                self.parents[right] = left


def read_index(directory, path, pin):
    raw = (directory / path.replace("/", "_")).read_bytes()
    assert len(raw) == pin["bytes"] and sha256(raw).hexdigest() == pin["sha256"]
    output = lzma.decompress(raw)
    assert len(output) < 3_000_000
    return output.decode("utf-8")


def binary_indexes(text, arch):
    primary, direct = defaultdict(set), defaultdict(set)
    for record in paragraphs(text):
        if record["Architecture"] == arch:
            primary[record["Package"]].add((record["Version"], exact_source(record)))
    for stanza in re.split(r"\n\n+", text):
        if independent_field(stanza, "Architecture") == arch:
            direct[independent_field(stanza, "Package")].add(independent_field(stanza, "Version"))
    assert {package: {version for version, _ in labels} for package, labels in primary.items()} == direct
    return primary, direct


def snapshots(plan, signature, grouping):
    snapshots_by_time = defaultdict(dict)
    raw_oracles = defaultdict(dict)
    usage = Counter()
    for entry in signature["releases"]:
        time = entry["requested_import"]
        codename = entry["codename"]
        directory = WORK / time / codename
        expect = entry["indexes"]
        component = plan["component"]
        source_path = f"{component}/source/Sources.xz"
        records = list(paragraphs(read_index(directory, source_path, expect[source_path])))
        source_keys = {(record["Package"], record["Version"]) for record in records}
        usage["source_stanzas"] += len(records)
        for record in records:
            grouping.add(record["Package"], record)
        for arch in plan["architectures"]:
            binary_path = f"{component}/binary-{arch}/Packages.xz"
            binary, direct = binary_indexes(read_index(directory, binary_path, expect[binary_path]), arch)
            for package, labels in binary.items():
                usage["exact_index_keys_compared"] += 1
                if len(labels) != 1:
                    usage["ambiguous_binary_keys_excluded"] += 1
                    continue
                value, source = next(iter(labels))
                if source not in source_keys:
                    usage["no_exact_corresponding_source_stanza_excluded"] += 1
                    continue
                address = package, codename, arch
                assert direct[package] == {value}
                assert address not in snapshots_by_time[time]
                snapshots_by_time[time][address] = (value, source[0])
                raw_oracles[time][address] = next(iter(direct[package]))
                usage["unique_binary_keys_admitted"] += 1
    return snapshots_by_time, raw_oracles, usage


def candidates(plan, observed, grouping):
    result = {}
    target = plan["target_codename"]
    other_code = next(code for code in plan["codenames"] if code != target)
    for phase, times in plan["plan_time_groups"].items():
        known = set()
        blocks = {}
        for left, right in zip(times, times[1:]):
            before, after = observed[left], observed[right]
            changes, eligible = {}, {}
            for key, (old, source) in sorted(before.items()):
                package, codename, arch = key
                if codename != target or key not in after or after[key][1] != source or after[key][0] == old:
                    continue
                changes[key] = grouping.find(source)
                stable = lambda k: k in before and before[k] == after.get(k) and before[k][0] not in {old, after[key][0]}
                control = package, other_code, arch
                if key in known or not stable(control) or grouping.find(before[control][1]) != grouping.find(source):
                    continue
                alt_arch = next(value for value in plan["architectures"] if value != arch)
                other = package, codename, alt_arch
                strict_arch = (stable(other) and grouping.find(before[other][1]) == grouping.find(source))
                eligible[key] = {
                    "control": control,
                    "source_group": grouping.find(source),
                    "source": source,
                    "other_arch_unchanged_distinct": strict_arch,
                }
                known.add(key)
            blocks[left, right] = changes, eligible
        result[phase] = blocks
    return result


def match_shams(eligible, changes):
    chosen = {}
    edges = {
        key: [donor for donor, group in sorted(changes.items())
              if group != row["source_group"] and donor not in {key, row["control"]}]
        for key, row in eligible.items()
    }

    def place(key, seen):
        for donor in edges[key]:
            if donor in seen:
                continue
            seen.add(donor)
            if donor not in chosen or place(chosen[donor], seen):
                chosen[donor] = key
                return True
        return False

    for key in sorted(eligible):
        place(key, set())
    return {key: donor for donor, key in chosen.items()}


def indexed_oracle(source, update, deleted, addresses):
    db = sqlite3.connect(":memory:")
    try:
        db.execute("create table archive (p, c, a, version, primary key (p,c,a))")
        db.executemany("insert into archive values (?,?,?,?)", [
            (*key, version) for key, (version, _) in source.items()
        ])
        if update:
            key, version = update
            changed = db.execute("update archive set version=? where p=? and c=? and a=?",
                                 (version, *key)).rowcount
            assert changed == 1
        if deleted:
            assert db.execute("delete from archive where p=? and c=? and a=?", deleted).rowcount == 1
        values = []
        for address in addresses:
            row = db.execute("select version from archive where p=? and c=? and a=?", address).fetchone()
            values.append(row[0] if row else None)
        return values
    finally:
        db.close()


def views(key, control, donor, observed, raw, left, right, component):
    before, after = raw[left], raw[right]
    addresses = (key, control, donor)
    assert before[key] != after[key] and before[control] == after[control] and before[donor] != after[donor]
    tail = sorted(k for k, v in before.items() if after.get(k) == v and k not in addresses)[:32]
    assert len(tail) == 32
    query = json.dumps((key[0], key[1], component, key[2], "Version"), separators=(",", ":")).encode()

    def visible(snapshot):
        records = [(k, snapshot[k]) for k in tail]
        return json.dumps(records, separators=(",", ":")).encode() + b"\n" + query

    options = (
        (None, None, [before[a] for a in addresses]),
        ((key, after[key]), None, [after[key], before[control], before[donor]]),
        ((donor, after[donor]), None, [before[key], before[control], after[donor]]),
        ((control, after[control]), None, [before[a] for a in addresses]),
        (None, key, [None, before[control], before[donor]]),
    )
    base = visible(before)
    for update, delete, expected in options:
        assert indexed_oracle(observed[left], update, delete, addresses) == expected
        oracle_view = before.copy()
        if update:
            written, value = update
            oracle_view[written] = value
        if delete:
            del oracle_view[delete]
        assert [oracle_view.get(address) for address in addresses] == expected
        assert visible(oracle_view) == base
    assert visible(after) == base
    return len(options)


def qualify(plan, grouping, observed, direct):
    potentials = candidates(plan, observed, grouping)
    output = {}
    excluded = set()
    for phase, blocks in reversed(tuple(potentials.items())):
        rows = Counter()
        families, donors, raw_sources = set(), set(), set()
        publication_blocks = 0
        for (left, right), (changes, eligible) in blocks.items():
            rows["revised_target_addresses"] += len(changes)
            rows["unfiltered_canonical_control_addresses"] += len(eligible)
            target_rows = {key: row for key, row in eligible.items() if row["source_group"] not in excluded}
            available = {key: component for key, component in changes.items() if component not in excluded}
            matched = match_shams(target_rows, available)
            if matched:
                publication_blocks += 1
            rows["after_family_exclusion_addresses"] += len(target_rows)
            rows["matched_sham_cases"] += len(matched)
            for key, donor in matched.items():
                row = target_rows[key]
                families.add(row["source_group"])
                donors.add(available[donor])
                raw_sources.add(row["source"])
                rows["also_distinct_unchanged_alternate_architecture"] += row["other_arch_unchanged_distinct"]
                rows["oracle_and_same_local_bytes_views"] += views(
                    key, row["control"], donor, observed, direct, left, right, plan["component"]
                )
        assert not (families | donors) & excluded
        for _, eligible in blocks.values():
            families_to_reserve = {row["source_group"] for row in eligible.values() if row["source_group"] not in excluded}
            excluded.update(families_to_reserve)
        excluded.update(donors)
        output[phase] = {
            **rows,
            "source_packages_in_matched_targets": len(raw_sources),
            "coalesced_source_groups_in_matched_targets": len(families),
            "coalesced_source_groups_in_shams": len(donors),
            "sampled_publication_blocks_with_matched_shams": publication_blocks,
        }
    return output


def main():
    signed_path = WORK / "signed-index-pins.json"
    index_path = WORK / "imm-receipts.json"
    plan = json.loads(PLAN.read_bytes())
    signed = json.loads(signed_path.read_bytes())
    assert signed["plan_sha256"] == sha256(PLAN.read_bytes()).hexdigest()
    index = json.loads(index_path.read_bytes())
    for release in signed["releases"]:
        for path, pin in release["indexes"].items():
            row = index[release["requested_import"]][release["codename"]][path]
            assert (row["bytes"], row["sha256"]) == (pin["bytes"], pin["sha256"])
    groups = Components()
    observed, direct, totals = snapshots(plan, signed, groups)
    totals["source_packages"] = len(groups.parents)
    totals["coalesced_source_groups"] = len({groups.find(key) for key in groups.parents})
    totals["project_identity_keys"] = len(groups.ids)
    assert sum(totals[key] for key in ("unique_binary_keys_admitted", "ambiguous_binary_keys_excluded",
                                     "no_exact_corresponding_source_stanza_excluded")) == totals["exact_index_keys_compared"]
    outcomes = qualify(plan, groups, observed, direct)
    report = {
        "protocol": plan["protocol"] + "-receipt",
        "scope": "Historical archive source-only pilot at nine fixed sampled capture imports.",
        "plan_sha256": signed["plan_sha256"],
        "audit_script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "signed_index_manifest_sha256": sha256(signed_path.read_bytes()).hexdigest(),
        "downloaded_index_manifest_sha256": sha256(index_path.read_bytes()).hexdigest(),
        "counts": totals,
        "cohorts": outcomes,
        "gates": {
            "exact_independent_index_version_values": "all compared rows agree",
            "independent_index_and_sql_view_replay": "every matched view agrees including genuine sham and no-op",
            "same_stateless_input_bytes_for_replica_views": "every matched view agrees",
            "train_test_power": "not evaluated in the non-training pilot",
        },
    }
    (WORK.parent / "pilot-qualification.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"counts": totals, "cohorts": outcomes}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
