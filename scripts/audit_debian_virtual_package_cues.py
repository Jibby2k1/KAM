"""Count virtual-package cue ambiguity on two previously authenticated fit/dev transitions."""
from collections import Counter, defaultdict
from hashlib import file_digest, sha256
import json
import lzma
from pathlib import Path
import re
import sys

FIELD = re.compile(rb"^([A-Za-z-]+): ([^\r\n]+)$", re.M)
PACKAGE = rb"[a-z0-9][a-z0-9+.-]+"
PROVIDES = re.compile(rb"(" + PACKAGE + rb")(?:\s*\(\s*=\s*([^\s()]+)\s*\))?")
WANTED = {b"Architecture", b"Package", b"Provides", b"Version", b"Source"}
INDEX = "main/binary-amd64/Packages.xz"


def scan(path):
    concrete, providers, families = defaultdict(set), defaultdict(set), defaultdict(set)
    versioned_edges = 0
    with lzma.open(path, "rb") as file:
        paragraphs = file.read().split(b"\n\n")
    for block in paragraphs:
        fields = {key: value for key, value in FIELD.findall(block) if key in WANTED}
        if fields.get(b"Architecture") != b"amd64":
            continue
        name, version = fields[b"Package"], fields[b"Version"]
        concrete[name].add(version)
        families[name].add(fields.get(b"Source", name).split(b" ", 1)[0])
        if b"Provides" not in fields:
            continue
        for entry in fields[b"Provides"].split(b","):
            match = PROVIDES.fullmatch(entry.strip())
            assert match is not None, entry
            alias, provided_version = match.groups()
            versioned_edges += provided_version is not None
            providers[alias].add(name)
    active = {alias: addresses | ({alias} if alias in concrete else set())
              for alias, addresses in providers.items()}
    return concrete, active, families, {
        "concrete_addresses": len(concrete),
        "concrete_addresses_with_multiple_versions": sum(len(v) != 1 for v in concrete.values()),
        "called_virtual": len(active),
        "virtual_and_concrete": len(active.keys() & concrete.keys()),
        "one_candidate": sum(len(v) == 1 for v in active.values()),
        "multiple_candidates": sum(len(v) > 1 for v in active.values()),
        "name_pair_edges": sum(map(len, active.values())),
        "stanza_entries_with_versioned_provides": versioned_edges,
    }


def comparison(left, right):
    names_before, alias_before, families_before, _ = left
    names_after, alias_after, families_after, _ = right
    shared = alias_before.keys() & alias_after.keys()
    counts = Counter()
    changed_providers, changed_source_names = set(), set()
    lexical = Counter()
    for alias in shared:
        before, after = alias_before[alias], alias_after[alias]
        if before != after:
            counts["provider_set_changed"] += 1
        if len(before) != 1 or len(after) != 1:
            counts["ambiguous_on_one_or_both_sides"] += 1
            continue
        if before != after:
            counts["unique_provider_replaced"] += 1
            continue
        package = next(iter(before))
        if alias == package:
            counts["unique_self_name"] += 1
            continue
        versions_left, versions_right = names_before[package], names_after[package]
        if len(versions_left) != 1 or len(versions_right) != 1:
            counts["unique_same_other_provider_with_ambiguous_concrete_version"] += 1
            continue
        counts["unique_same_other_provider"] += 1
        if versions_left != versions_right:
            counts["unique_same_other_provider_with_changed_concrete_version"] += 1
            changed_providers.add(package)
            previous, current = next(iter(versions_left)), next(iter(versions_right))
            lexical["contains_entire_either_concrete_version"] += any(v in alias for v in (previous, current))
            lexical["contains_concrete_binary_name"] += package in alias
            lexical["rust_namespace_prefix"] += alias.startswith(b"librust-")
            family_left, family_right = families_before[package], families_after[package]
            if family_left == family_right and len(family_left) == 1:
                changed_source_names.update(family_left)
    return {"shared_virtual_names": len(shared), "appeared": len(alias_after.keys() - shared),
            "disappeared": len(alias_before.keys() - shared),
            "distinct_changed_concrete_providers": len(changed_providers),
            "distinct_stable_source_names_of_changed_providers": len(changed_source_names),
            "lexical_flags_among_unique_provider_version_changes": dict(lexical), **dict(counts)}


def main(root, output):
    signed_bytes = (root / "snapshots/signed-budget.json").read_bytes()
    signed = json.loads(signed_bytes)
    plan = json.loads((root / "plan.json").read_bytes())
    ledger = json.loads((root / "bounded-fetch-ledger.json").read_bytes())
    assert ledger["signed_budget_sha256"] == sha256(signed_bytes).hexdigest()
    assert signed["plan_sha256"] == sha256((root / "plan.json").read_bytes()).hexdigest()
    lookup = {r["requested_import"]: r for r in signed["releases"] if r["codename"] == plan["target_codename"]}
    result = {}
    for phase in ("fit", "development"):
        days = plan["plan_time_groups"][phase][:2]
        assert set(days).isdisjoint(plan["plan_time_groups"]["evaluation"])
        history, rows = [], []
        for day in days:
            release = lookup[day]
            pin = release["indexes"][INDEX]
            assert ledger["verified"][pin["sha256"]]["ok"]
            raw = root / "indexes" / (pin["sha256"] + ".xz")
            with raw.open("rb") as stream:
                assert file_digest(stream, "sha256").hexdigest() == pin["sha256"]
            assert raw.stat().st_size == pin["bytes"]
            observations = scan(raw)
            history.append(observations)
            rows.append({"requested_import": day, "effective_import": release["effective_import"],
                         "index_sha256": pin["sha256"], "stats": observations[-1]})
        result[phase] = {"snapshots": rows, "transition": comparison(*history)}
    data = {"protocol": "debian-provides-unversioned-cue-source-probe-v2",
            "data_scope": "sid main amd64 architecture records, first chronological transition per fit/dev phase",
            "semantics": "Unversioned virtual-package cues can refer to concrete names and every declared provider. Provider candidates are deduplicated by concrete binary name. Transition versions are concrete binary Version values.",
            "official_source": "https://www.debian.org/doc/debian-policy/ch-relationships.html#virtual-packages-provides",
            "limitations": "No model result or evidence of transfer. Common virtual names need group holdout. The restricted amd64 architecture slice omits Architecture: all and is not a distro-wide dependency resolver.",
            "holdout_indexes_opened": 0, "signed_budget_sha256": sha256(signed_bytes).hexdigest(),
            "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(), "phases": result}
    output.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
