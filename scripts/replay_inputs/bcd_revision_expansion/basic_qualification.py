"""Independent source-only count and digest audit for the pinned MDN expansion."""

from base64 import b64decode
from collections import Counter, defaultdict
from hashlib import sha256, sha512
from pathlib import Path
import argparse
import io
import json
import re
import tarfile


EXPECTED_PLAN = "f52ec15fab4647574dd0e4c6347290ae75b789608983fd1f2d9bcfebca424495"
PHASES = ("fit", "development", "test")
BROWSERS = {"chrome", "firefox", "safari"}
NAMESPACES = ("api", "css", "html", "javascript", "mathml", "svg")
VERSION = re.compile(r"[0-9]+(?:\.[0-9]+)*\Z")


def source_catalog(archives, source):
    expected_prefix = "https://registry.npmjs.org/@mdn/browser-compat-data/-/"
    name = f"browser-compat-data-{source['version']}.tgz"
    assert source["publisher_tarball"] == expected_prefix + name
    raw = (archives / name).read_bytes()
    algo, digest = source["registry_integrity"].split("-", 1)
    assert algo == "sha512" and sha512(raw).digest() == b64decode(digest, validate=True)
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tar:
        files = {}
        for name in ("data.json", "package.json"):
            info = tar.getmember(f"package/{name}")
            assert info.isfile() and 0 < info.size < 30_000_000
            with tar.extractfile(info) as member:
                files[name] = member.read()
    package = json.loads(files["package.json"])
    assert package["name"] == "@mdn/browser-compat-data" and package["version"] == source["version"]
    catalog = json.loads(files["data.json"])
    assert catalog["__meta"]["version"] == source["version"]
    return catalog, {
        "version": source["version"],
        "package": source["publisher_tarball"],
        "published_at": source["published_at"],
        "registry_integrity": source["registry_integrity"],
        "git_head": source["source_git_commit"],
        "tarball_sha256": sha256(raw).hexdigest(),
        "data_json_sha256": sha256(files["data.json"]).hexdigest(),
        "package_json_sha256": sha256(files["package.json"]).hexdigest(),
    }


def scan_catalog(catalog):
    pending = [((key,), catalog[key]) for key in NAMESPACES if key in catalog]
    result = {}
    while pending:
        path, node = pending.pop()
        compat = node.get("__compat", {})
        for browser, assertion in compat.get("support", {}).items():
            if browser in BROWSERS and type(assertion) is dict and list(assertion) == ["version_added"]:
                value = assertion["version_added"]
                if value is False or type(value) is str and VERSION.fullmatch(value):
                    address = (*path, browser)
                    assert address not in result
                    result[address] = value
        pending.extend(
            ((*path, key), value) for key, value in node.items()
            if key != "__compat" and type(value) is dict
        )
    return result


def owner(address):
    return address[:-1][:2 if address[0] == "api" else 3]


def compare_catalogs(previous, current):
    changed = {key: (value, current[key]) for key, value in previous.items()
               if key in current and value != current[key]}
    stable = {key: value for key, value in previous.items() if key in current and value == current[key]}
    browser_values = defaultdict(set)
    feature_values = defaultdict(set)
    for key, value in stable.items():
        browser_values[key[:-1]].add(value)
        feature_values[key[:-2], key[-1], owner(key)].add(value)
    for key, pair in sorted(changed.items()):
        previous_value, current_value = pair
        if not browser_values[key[:-1]].difference(pair):
            continue
        if not feature_values[key[:-2], key[-1], owner(key)].difference(pair):
            continue
        kind = ("addition" if previous_value is False else
                "removal" if current_value is False else "numeric correction")
        yield key, kind


def summarize(rows, package_count):
    return {
        "release_packages": package_count,
        "changed_addresses": len(rows),
        "family_blocks": len({owner(row) for row in rows}),
        "end_release_blocks": len({release for release, _ in rows.values()}),
        "support_kind": dict(Counter(kind for _, kind in rows.values())),
        "browser": dict(Counter(row[-1] for row in rows)),
        "feature_namespace": dict(Counter(row[0] for row in rows)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("archives", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw = args.plan.read_bytes()
    assert sha256(raw).hexdigest() == EXPECTED_PLAN
    plan = json.loads(raw)
    ordered = [item for phase in PHASES for item in plan["sources"][phase]]
    assert len(ordered) == len({item["version"] for item in ordered}) == 122
    times = [item["published_at"] for item in ordered]
    assert times == sorted(set(times))

    reservations = set()
    result = {}
    for phase in reversed(PHASES):
        previous = None
        earliest = {}
        packages = []
        for source in plan["sources"][phase]:
            catalog, pin = source_catalog(args.archives, source)
            packages.append(pin)
            current = scan_catalog(catalog)
            if previous is not None:
                for address, kind in compare_catalogs(previous, current):
                    earliest.setdefault(address, (source["version"], kind))
            previous = current
        disjoint = {key: event for key, event in earliest.items() if owner(key) not in reservations}
        reservations.update(map(owner, disjoint))
        result[phase] = {
            "packages": packages,
            "before_family_exclusion": summarize(earliest, len(packages)),
            "after_family_exclusion": summarize(disjoint, len(packages)),
        }
    observed = {phase: result[phase]["after_family_exclusion"] for phase in PHASES}
    limits = plan["stage_gates"]
    gates = {
        phase: observed[phase]["family_blocks"] >= limits["minimum_components_after_coalescing_and_sham"][phase]
        for phase in PHASES
    }
    gates["test_release_blocks"] = observed["test"]["end_release_blocks"] >= limits["minimum_test_publication_blocks"]
    receipt = {
        "protocol": "kam-ld06-bcd-revision-expansion-basic-v1",
        "plan_sha256": EXPECTED_PLAN,
        "audit_script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "scope": "Integrity and initially disjoint namespace-family capacity only. No benchmark rows, fitting, or model outcomes.",
        "all_tarballs_match_registry_sha512_and_package_metadata": True,
        "cohorts": result,
        "basic_gates": gates,
        "advanced_qualification_required": all(gates.values()),
    }
    args.output.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"basic_gates": gates, "counts": observed}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
