#!/usr/bin/env python3
"""Verify the MDN Browser Compatibility Data qualification receipt from public tarballs."""

from __future__ import annotations

import argparse
from base64 import b64encode
from collections import Counter, defaultdict
from hashlib import sha256, sha512
import io
import json
from pathlib import Path
import re
import tarfile
from typing import NamedTuple


BROWSERS = ("chrome", "firefox", "safari")
NAMESPACES = ("api", "css", "html", "javascript", "mathml", "svg")
PHASES = ("fit", "development", "test")
NUMERIC_VERSION = re.compile(r"[0-9]+(?:\.[0-9]+)*\Z")
PACKAGE_URL = "https://registry.npmjs.org/@mdn/browser-compat-data/-/"
Address = tuple[str, ...]


class Event(NamedTuple):
    address: Address
    release: str
    kind: str


def package_data(path, package):
    version = package["version"]
    name = f"browser-compat-data-{version}.tgz"
    if package["package"] != PACKAGE_URL + name:
        raise ValueError(f"unexpected publisher URL for {version}")
    data = (path / name).read_bytes()
    integrity = "sha512-" + b64encode(sha512(data).digest()).decode("ascii")
    if integrity != package["registry_integrity"] or sha256(data).hexdigest() != package["tarball_sha256"]:
        raise ValueError(f"package digest mismatch for {version}")
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        member = archive.getmember("package/data.json")
        if not member.isfile():
            raise ValueError(f"data.json is not a file for {version}")
        with archive.extractfile(member) as extracted:
            raw = extracted.read()
    if sha256(raw).hexdigest() != package["data_json_sha256"]:
        raise ValueError(f"data.json digest mismatch for {version}")
    result = json.loads(raw)
    if result["__meta"]["version"] != version:
        raise ValueError(f"catalog version mismatch for {version}")
    return result


def statements(node, path):
    support = node.get("__compat", {}).get("support", {})
    for browser in BROWSERS:
        statement = support.get(browser)
        if not isinstance(statement, dict) or set(statement) != {"version_added"}:
            continue
        value = statement["version_added"]
        if value is False or isinstance(value, str) and NUMERIC_VERSION.fullmatch(value):
            yield path + (browser,), value
    for name, child in node.items():
        if name != "__compat" and isinstance(child, dict):
            yield from statements(child, path + (name,))


def family(address):
    feature = address[:-1]
    root_length = 2 if feature[0] == "api" else 3
    return feature[:root_length]


def events(before, after, version):
    unchanged = {key for key, value in before.items() if after.get(key) == value}
    unchanged_siblings = defaultdict(list)
    for key in unchanged:
        unchanged_siblings[key[:-2] + (key[-1],)].append(key)
    for address in sorted(before.keys() & after.keys()):
        old, new = before[address], after[address]
        if old == new:
            continue
        values = {old, new}
        has_browser_control = any(
            neighbor in unchanged and before[neighbor] not in values
            for neighbor in (address[:-1] + (browser,) for browser in BROWSERS)
        )
        if not has_browser_control:
            continue
        has_feature_control = any(
            family(neighbor) == family(address) and before[neighbor] not in values
            for neighbor in unchanged_siblings[address[:-2] + (address[-1],)]
        )
        if not has_feature_control:
            continue
        kind = "numeric correction"
        if old is False:
            kind = "addition"
        if new is False:
            kind = "removal"
        yield Event(address, version, kind)


def capacity(rows, package_count):
    return {
        "release_packages": package_count,
        "changed_addresses": len(rows),
        "family_blocks": len({family(row.address) for row in rows}),
        "end_release_blocks": len({row.release for row in rows}),
        "support_kind": dict(Counter(row.kind for row in rows)),
        "browser": dict(Counter(row.address[-1] for row in rows)),
        "feature_namespace": dict(Counter(row.address[0] for row in rows)),
    }


def qualify(cohorts, archive_dir):
    all_packages = [package for phase in PHASES for package in cohorts[phase]["packages"]]
    all_versions = [package["version"] for package in all_packages]
    all_dates = [package["published_at"] for package in all_packages]
    if len(set(all_versions)) != len(all_versions) or all_dates != sorted(set(all_dates)):
        raise ValueError("publication windows overlap or are out of order")
    used_families = set()
    result = {}
    for phase in reversed(PHASES):
        packages = cohorts[phase]["packages"]
        prior = None
        earliest = {}
        for package in packages:
            data = package_data(archive_dir, package)
            rows = dict(
                row for namespace in NAMESPACES
                if namespace in data
                for row in statements(data[namespace], (namespace,))
            )
            if prior is not None:
                for event in events(prior, rows, package["version"]):
                    earliest.setdefault(event.address, event)
            prior = rows
        distinct = list(earliest.values())
        fresh = [row for row in distinct if family(row.address) not in used_families]
        used_families.update(family(row.address) for row in fresh)
        result[phase] = {
            "before_family_exclusion": capacity(distinct, len(packages)),
            "after_family_exclusion": capacity(fresh, len(packages)),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("archives", type=Path, help="directory of official tarballs named as in receipt")
    args = parser.parse_args()
    receipt = json.loads(args.receipt.read_bytes())
    if receipt["protocol"] != "kam-ld06-bcd-revision-qualification-v1":
        raise ValueError("unexpected qualification receipt protocol")
    if sha256(Path(__file__).read_bytes()).hexdigest() != receipt["auditor_sha256"]:
        raise ValueError("auditor digest mismatch")
    counts = qualify(receipt["cohorts"], args.archives)
    expected = {
        phase: {key: receipt["cohorts"][phase][key] for key in counts[phase]}
        for phase in PHASES
    }
    if counts != expected:
        raise ValueError("qualification count mismatch")
    observed = {phase: counts[phase]["after_family_exclusion"] for phase in PHASES}
    gate = receipt["basic_capacity_gate"]
    passed = all(
        observed[phase]["family_blocks"] >= minimum
        for phase, minimum in gate["minimum_families"].items()
    ) and observed["test"]["end_release_blocks"] >= gate["minimum_test_release_blocks"]
    if passed != gate["passed"]:
        raise ValueError("qualification gate mismatch")
    print(json.dumps({"verified": True, "basic_capacity_gate_passed": passed, "counts": observed},
                     indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
