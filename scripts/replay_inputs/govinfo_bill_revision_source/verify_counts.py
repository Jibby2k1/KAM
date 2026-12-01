#!/usr/bin/env python3
"""Offline count-only audit of the frozen E140 GovInfo source capture."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from datetime import date
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import json
import re
from unicodedata import normalize
from urllib.parse import urlsplit
from xml.dom import Node, minidom

BLOCKS = (113, 114, 115, 116)
MODS_NS = "http://www.loc.gov/mods/v3"
PREMIS_NS = "info:lc/xmlns/premis-v2"
PATH_TAGS = {"title", "subtitle", "chapter", "division", "part", "subpart", "section"}
QUOTE_TAGS = {"quoted-block", "quoted-inline"}
WRITTEN_SCALE = {"thousand", "million", "billion", "trillion"}
FILE_KINDS = ("text", "mods", "premis")


def require(condition, failure):
    if not condition:
        raise ValueError(failure)


def load_json(path):
    return json.loads(path.read_bytes())


def digest(payload):
    return sha256(payload).hexdigest()


def elements(node, local_name=None):
    return [
        child for child in node.childNodes
        if child.nodeType == Node.ELEMENT_NODE
        and (local_name is None or child.localName == local_name)
    ]


def inner_text(node):
    chunks = []
    for child in node.childNodes:
        if child.nodeType in (Node.TEXT_NODE, Node.CDATA_SECTION_NODE):
            chunks.append(child.data)
        elif child.nodeType == Node.ELEMENT_NODE:
            chunks.append(inner_text(child))
    return "".join(chunks)


def normalized(text):
    return " ".join(normalize("NFKC", text).split())


def text_if_single(node, local_name):
    children = elements(node, local_name)
    return normalized(inner_text(children[0])) if len(children) == 1 else ""


def read_issue_day(raw, edition):
    with minidom.parseString(raw) as document:
        root = document.documentElement
        require((root.namespaceURI, root.localName) == (MODS_NS, "mods"), "Invalid MODS root")
        record_ids = [
            node for info in elements(root, "recordInfo") for node in elements(info, "recordIdentifier")
            if node.namespaceURI == MODS_NS and node.getAttribute("source") == "DGPO"
        ]
        require(len(record_ids) == 1 and normalized(inner_text(record_ids[0])) == edition,
                "Official MODS record identity mismatch")
        detail_links = [
            node for location in elements(root, "location") for node in elements(location, "url")
            if node.namespaceURI == MODS_NS and node.getAttribute("displayLabel") == "Content Detail"
        ]
        require(len(detail_links) == 1, "MODS package link missing or ambiguous")
        link = urlsplit(normalized(inner_text(detail_links[0])))
        require(link.hostname == "www.govinfo.gov" and link.path.endswith("/" + edition),
                "MODS package link identity mismatch")
        issue_elements = document.getElementsByTagNameNS(MODS_NS, "dateIssued")
        require(len(issue_elements) == 1
                and issue_elements[0].parentNode.localName == "originInfo"
                and issue_elements[0].getAttribute("encoding") == "w3cdtf",
                "Missing unique MODS encoded issue day")
        day = normalized(inner_text(issue_elements[0]))
        require(bool(re.fullmatch("[0-9]{4}-[0-9]{2}-[0-9]{2}", day)), "Issue day is imprecise")
        return date.fromisoformat(day)


def check_fixity(raw, edition, text_digest):
    with minidom.parseString(raw) as document:
        root = document.documentElement
        require((root.namespaceURI, root.localName) == (PREMIS_NS, "premis"), "Invalid PREMIS root")
        matches = [
            node for node in elements(root, "object")
            if node.namespaceURI == PREMIS_NS and text_if_single(node, "originalName") == edition + ".xml"
        ]
        require(len(matches) == 1, "PREMIS edition XML object missing or ambiguous")
        fixities = [
            fixity for char in elements(matches[0], "objectCharacteristics")
            for fixity in elements(char, "fixity")
            if fixity.namespaceURI == PREMIS_NS
        ]
        require(len(fixities) == 1, "PREMIS fixity missing or ambiguous")
        algo = text_if_single(fixities[0], "messageDigestAlgorithm").replace("-", "").lower()
        witnessed = text_if_single(fixities[0], "messageDigest").lower()
        require(algo == "sha256" and witnessed == text_digest, "Official PREMIS digest mismatch")


def dollar_literal(text):
    """Read an isolated fixed-point USD literal, returning cents and character span."""
    if text.count("$") != 1:
        return None
    start = text.index("$")
    if start and (text[start - 1].isalnum() or text[start - 1] == "_"):
        return None
    match = re.match(r"[0-9,]+(?:\.[0-9]+)?", text[start + 1:])
    if match is None:
        return None
    end = start + 1 + match.end()
    suffix = text[end:]
    if suffix and (suffix[0].isdecimal() or suffix[0] == ","
                   or re.match(r"\.[0-9]", suffix)):
        return None
    whole, dot, fraction = match.group().partition(".")
    groups = whole.split(",")
    if not groups[0] or (len(groups) > 1
                         and not (len(groups[0]) <= 3 and all(len(s) == 3 for s in groups[1:]))):
        return None
    if dot and len(fraction) != 2:
        return None
    if suffix and suffix[0].isspace():
        scale = re.match(r"\w+", suffix.lstrip())
        if scale and scale.group().casefold() in WRITTEN_SCALE:
            return None
    return 100 * int("".join(groups)) + int(fraction or "0"), start, end


def section_sheet(raw):
    """Start from each leaf candidate and recover its full numbered ancestry."""
    with minidom.parseString(raw) as document:
        by_anchor = defaultdict(list)
        for section in document.getElementsByTagNameNS("*", "section"):
            if section.getElementsByTagNameNS("*", "section"):
                continue
            upward = []
            cursor = section
            while cursor.nodeType == Node.ELEMENT_NODE and cursor.localName not in QUOTE_TAGS:
                number = text_if_single(cursor, "enum") if cursor.localName in PATH_TAGS else ""
                if number:
                    upward.append((cursor.localName, number.casefold()))
                cursor = cursor.parentNode
            if cursor.nodeType == Node.ELEMENT_NODE:
                continue
            heading = text_if_single(section, "header").casefold()
            if not heading or not text_if_single(section, "enum"):
                continue
            body = normalized(" ".join(
                inner_text(child) for child in elements(section)
                if child.localName not in {"enum", "header"}
            ))
            by_anchor[tuple(reversed(upward)), heading].append(body)
        admitted = {}
        for key, bodies in by_anchor.items():
            if len(bodies) != 1:
                continue
            parsed = dollar_literal(bodies[0])
            if parsed is not None:
                cents, start, end = parsed
                admitted[key] = cents, bodies[0], (start, end)
        return admitted


def shingle_signature(body, span):
    start, end = span
    masked = (body[:start] + " monetary-value " + body[end:]).casefold()
    words = re.findall(r"\w+", masked)
    return {tuple(words[i:i + 5]) for i in range(max(1, len(words) - 4))}


def close_duplicates(rows):
    """Every node with any edge belongs to a non-singleton component."""
    incident = set()
    for (i, a), (j, b) in combinations(enumerate(rows), 2):
        common = len(a["signature"] & b["signature"])
        total = len(a["signature"]) + len(b["signature"]) - common
        same_body = a["anchor"] == b["anchor"] and a["body"] == b["body"]
        if 10 * common >= 9 * total or same_body:
            incident.update((i, j))
    return incident


def fixture():
    cases = {
        "set to $1,234.56.": 123456,
        "$0": 0,
        "($12\u00a0in funds)": 1200,
        "$1,23": None,
        "$12.345": None,
        "$12.34,": None,
        "$12.34.56": None,
        "A$12": None,
        "$12 million": None,
        "$12 and $13": None,
    }
    for snippet, expected in cases.items():
        found = dollar_literal(snippet)
        require((found[0] if found is not None else None) == expected, "USD fixture failed")
    sheet = section_sheet(b"""
        <bill><title><enum>II</enum><section><enum>201.</enum><header>Amount</header>
        <text>Credit <em>may</em> reach $40.00.</text></section>
        <section><enum>202.</enum><header>Outer</header><quoted-inline>
        <section><enum>203.</enum><header>Quoted</header><text>$1.</text></section>
        </quoted-inline></section></title></bill>
    """)
    key = (("title", "ii"), ("section", "201.")), "amount"
    require(len(sheet) == 1 and sheet[key][0] == 4000, "Leaf fixture failed")


def audit(capture, public_package):
    plan_file = capture / "frozen-index-v2" / "private-plan.json"
    metadata = load_json(plan_file.with_name("metadata-receipt.json"))
    inventory_file = capture / "bodies-v2" / "private-receipt.json"
    plan = load_json(plan_file)
    inventory = load_json(inventory_file)
    plan_digest = digest(plan_file.read_bytes())
    require(plan_digest == metadata["selection_sha256"], "Frozen roster digest mismatch")
    require(not metadata["selected_body_contents_opened"], "Capture lacks a pre-content selection marker")
    require(set(plan) == {str(block) for block in BLOCKS}, "Unexpected Congress coverage")
    manifest = {(row["edition"], row["kind"]): row for row in inventory}
    require(len(manifest) == len(inventory) == 288, "Body manifest cardinality mismatch")

    provenance = Counter()
    counts = {}
    choices = []
    observed = set()
    for congress in BLOCKS:
        rows = plan[str(congress)]
        require(len(rows) == len({row["bill"] for row in rows}) == 12, "Frozen bill cohort cardinality mismatch")
        block = counts[str(congress)] = dict.fromkeys((
            "admitted_pairs", "matched_leaf_section", "no_shared_unique_dollar_section",
            "shared_stable_leaves_before_selection", "shared_changed_leaves_before_selection",
        ), 0)
        for row in rows:
            days = []
            sheets = []
            bill = row["bill"]
            require(bool(re.fullmatch("[1-9][0-9]*", bill)), "Invalid bill number format")
            require(set(row["versions"]) == {"ih", "rh"}, "Bill roster role coverage mismatch")
            for role in ("ih", "rh"):
                edition = f"BILLS-{congress}hr{bill}{role}"
                listing = row["versions"][role]
                require(listing["name"] == edition + ".xml" and listing["session"] in {1, 2}
                        and 20 * 1024 <= listing["declared_size"] <= 250 * 1024,
                        "Edition roster or listed size mismatch")
                files = {}
                for kind in FILE_KINDS:
                    key = edition, kind
                    require(key in manifest and key not in observed, "Manifest edition/kind missing or repeated")
                    observed.add(key)
                    stated = manifest[key]
                    raw = (inventory_file.parent / edition / (kind + ".xml")).read_bytes()
                    actual_digest = digest(raw)
                    require(len(raw) == stated["bytes"] and actual_digest == stated["sha256"],
                            "Captured size or digest mismatch")
                    files[kind] = raw, actual_digest
                    provenance[f"{kind}_captures"] += 1
                    provenance["bytes"] += len(raw)
                day = read_issue_day(files["mods"][0], edition)
                check_fixity(files["premis"][0], edition, files["text"][1])
                days.append(day)
                provenance["verified_premis_text_pairs"] += 1
                provenance["verified_mods_identity_issue_days"] += 1
                sheets.append(section_sheet(files["text"][0]))
            require(days[0] < days[1], "Introduced and reported issue days are not strictly ordered")
            block["admitted_pairs"] += 1
            early, later = sheets
            common = early.keys() & later.keys()
            stable = sum(early[k][0] == later[k][0] for k in common)
            block["shared_stable_leaves_before_selection"] += stable
            block["shared_changed_leaves_before_selection"] += len(common) - stable
            if not common:
                block["no_shared_unique_dollar_section"] += 1
                continue
            block["matched_leaf_section"] += 1
            anchor = min(common)
            old_value, body, span = early[anchor]
            choices.append({
                "block": str(congress), "anchor": anchor, "body": body,
                "signature": shingle_signature(body, span),
                "old_value": old_value, "changed": old_value != later[anchor][0],
            })
    require(observed == manifest.keys(), "Captured roster and manifest differ")
    duplicates = close_duplicates(choices)
    results = {}
    for congress, block in counts.items():
        kept = [row for i, row in enumerate(choices) if i not in duplicates and row["block"] == congress]
        bins = defaultdict(Counter)
        for row in kept:
            bins[len(str(row["old_value"] // 100))][row["changed"]] += 1
        block["independent_eligible"] = len(kept)
        block["changed"] = sum(row["changed"] for row in kept)
        block["stable"] = len(kept) - block["changed"]
        block["matched_change_stable_pairs"] = sum(min(cell[True], cell[False]) for cell in bins.values())
        results[congress] = block

    ordered = sum(block["admitted_pairs"] for block in results.values())
    gate = sum(block["matched_change_stable_pairs"] > 0 for block in results.values()) >= 3
    require(ordered == 48 and provenance["verified_premis_text_pairs"] == 96
            and provenance["verified_mods_identity_issue_days"] == 96, "Incomplete source audit coverage")
    public_file = public_package / "receipts" / "aggregate.json"
    expected = load_json(public_file)
    manifest_hash = digest(inventory_file.read_bytes())
    protocol_hash = digest((public_package / "PROTOCOL.md").read_bytes())
    require(expected["known_source_plan_sha256"] == plan_digest
            and expected["file_receipt_sha256"] == manifest_hash
            and expected["protocol_sha256"] == protocol_hash == metadata["protocol_sha256"],
            "Private capture disagrees with public commitments")
    require(expected["file_requests"] == expected["files_received"] == len(observed)
            and expected["bytes"] == provenance["bytes"]
            and expected["passed"] == gate
            and expected["excluded_non_singleton_components"] == len(duplicates),
            "Independent capture totals or gate disagree with public receipt")
    for congress, result in results.items():
        require(all(result[k] == v for k, v in expected["match"][congress].items())
                and all(result[k] == v for k, v in expected["qualification"][congress].items()),
                "Independent leaf counts disagree with public receipt")
    return {
        "experiment": "E140 GovInfo bill-edition source qualification",
        "method": "Offline DOM ancestry, independent integer-cents scanner and duplicate-edge reconstruction",
        "sha256": {
            "roster": plan_digest, "body_manifest": manifest_hash,
            "protocol": protocol_hash, "published_aggregate": digest(public_file.read_bytes()),
            "independent_audit": digest(Path(__file__).read_bytes()),
        },
        "capture": dict(provenance),
        "strictly_ordered_bill_pairs": ordered,
        "by_congress": results,
        "totals": {key: sum(block[key] for block in results.values()) for key in (
            "no_shared_unique_dollar_section", "independent_eligible", "stable", "changed",
            "matched_change_stable_pairs",
        )},
        "excluded_non_singleton_component_members": len(duplicates),
        "structural_gate_passed": gate,
        "published_counts_match": True,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--public-package", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    fixture()
    report = audit(args.capture, args.public_package)
    with args.output.open("x") as output:
        json.dump(report, output, indent=2, sort_keys=True)
        output.write("\n")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
