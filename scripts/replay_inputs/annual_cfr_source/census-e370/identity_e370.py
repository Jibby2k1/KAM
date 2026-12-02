"""Owner-only count probe. No section text, comparisons, labels or source examples leave custody."""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass, field
import os
from pathlib import Path
from xml.etree import ElementTree as ET
from xml.parsers import expat

from contract_e370 import (CENSUS, CHAP_FIELDS, CHAPTER_PATHS, COVERS, FRAME, ID_AUTH, IDENTITY_V1, METADATA,
                          PART_ID, PROBE_DATES, PROTOCOL, ROOT, STUDY, TITLE_FIELDS, TITLE_PATHS,
                          TRANSPORT, VOLUME_FIELDS, XSD, Stop, actual_volume, canonical, chapter_matches,
                          edition_evidence, lexical_security, need, private_read, receipts, seal, title_volume_evidence)


PATTERNS = CHAP_FIELDS | CHAPTER_PATHS | COVERS | PROBE_DATES | TITLE_FIELDS | VOLUME_FIELDS | TITLE_PATHS
HIERARCHY = {"PART", "SUBCHAP", "SUBPART", "SUBJGRP", "SECTION"}
MAX_DEPTH, MAX_NODES = 72, 700_000


def within_chapter(path):
    return any(path[:n] in CHAPTER_PATHS for n in range(2, min(6, len(path) + 1)))


def consider(path):
    if path in PATTERNS:
        return True
    return (within_chapter(path) and (path[-1] in HIERARCHY or (
        path[-1] in ("HD", "PARTHD") and path[-2] == "PART")))


def needs_text(path):
    return path in CHAP_FIELDS | PROBE_DATES | TITLE_FIELDS | VOLUME_FIELDS or (
        len(path) >= 2 and path[-2:] in (("PART", "HD"), ("PART", "PARTHD")) and within_chapter(path))


def parse_tree(raw):
    try:
        root = ET.fromstring(raw)
    except ET.ParseError:
        raise Stop("ElementTree-malformed-or-unsupported-XML") from None
    need(root.tag == "CFRDOC", "ElementTree-root-not-CFRDOC")
    records = []
    pending = [(root, ROOT, (0,))]
    visited = 0
    while pending:
        element, path, indexes = pending.pop()
        visited += 1
        need(len(path) <= MAX_DEPTH and visited <= MAX_NODES, "ElementTree-structural-cap-exceeded")
        if consider(path):
            text = canonical("".join(element.itertext())) if needs_text(path) else ""
            records.append((path, indexes, text))
        counters = Counter()
        children = []
        for child in element:
            local = counters[child.tag]
            counters[child.tag] += 1
            children.append((child, path + (child.tag,), indexes + (local,)))
        pending.extend(reversed(children))
    return sorted(records)


@dataclass
class Open:
    name: str
    path: tuple
    indexes: tuple
    capture: bool
    text: list = field(default_factory=list)
    children: Counter = field(default_factory=Counter)


def parse_events(raw, allow_doctype):
    parser = expat.ParserCreate(namespace_separator="}")
    parser.buffer_text = True
    parser.SetParamEntityParsing(expat.XML_PARAM_ENTITY_PARSING_NEVER)
    opened, found = [], []
    roots, visited, declarations = 0, 0, 0

    def start(name, _attrs):
        nonlocal roots, visited
        visited += 1
        need(visited <= MAX_NODES and len(opened) < MAX_DEPTH, "Expat-structural-cap-exceeded")
        if not opened:
            roots += 1
            need(roots == 1 and name == "CFRDOC", "Expat-root-not-CFRDOC")
            path, indexes = (name,), (0,)
        else:
            outer = opened[-1]
            local = outer.children[name]
            outer.children[name] += 1
            path, indexes = outer.path + (name,), outer.indexes + (local,)
        opened.append(Open(name, path, indexes, needs_text(path)))

    def chars(text):
        for current in opened:
            if current.capture:
                current.text.append(text)

    def end(name):
        need(opened and opened[-1].name == name, "Expat-event-stack-mismatch")
        closed = opened.pop()
        if consider(closed.path):
            found.append((closed.path, closed.indexes, canonical("".join(closed.text))))

    def doctype(name, system, _public, internal):
        nonlocal declarations
        declarations += 1
        need(allow_doctype and declarations == 1 and name == "CFRDOC" and system and not internal,
             "Expat-nonpassive-DTD-forbidden")

    def reject(*_args):
        raise Stop("Expat-entity-processing-forbidden")

    parser.StartElementHandler = start
    parser.EndElementHandler = end
    parser.CharacterDataHandler = chars
    parser.StartDoctypeDeclHandler = doctype
    parser.EntityDeclHandler = reject
    parser.UnparsedEntityDeclHandler = reject
    parser.ExternalEntityRefHandler = reject
    parser.SkippedEntityHandler = reject
    try:
        for offset in range(0, len(raw), 65536):
            parser.Parse(raw[offset:offset+65536], False)
        parser.Parse(b"", True)
    except expat.ExpatError:
        raise Stop("Expat-malformed-or-unsupported-XML") from None
    need(roots == 1 and not opened and declarations == int(allow_doctype), "Expat-incomplete-document-or-DTD")
    return sorted(found)


def identified_projection(raw):
    passive = lexical_security(raw)
    left = parse_tree(raw)
    right = parse_events(raw, passive)
    need(left == right, "independent-edition-identity-paths-disagree")
    return left, passive


def identity(raw, spec):
    fields, passive = identified_projection(raw)
    chapter, scope = chapter_matches(fields, spec)
    part_headers = Counter()
    total_parts = 0
    for path, indexes, text in fields:
        matching_parent = next((parent for parent, key in chapter
                                if path[:len(parent)] == parent and indexes[:len(key)] == key), None)
        if matching_parent is None:
            continue
        relative = path[len(matching_parent):]
        if relative in (("PART",), ("SUBCHAP", "PART")):
            total_parts += 1
        if relative[-1:] in (("HD",), ("PARTHD",)) and relative[:-1] in (("PART",), ("SUBCHAP", "PART")):
            if PART_ID.fullmatch(text):
                part_headers[(path[:-1], indexes[:-1])] += 1
    fields_seen = Counter("/".join(path[1:]) for path, _, _ in fields if path in PATTERNS)
    outcome = {
        **edition_evidence(fields, spec["revision"]), **title_volume_evidence(fields, spec), **scope,
        "XML_both_parsers_equal": True, "passive_external_DTD_ignored": passive,
        "schema_identity_field_counts": dict(sorted(fields_seen.items())),
        "target_scope_part_containers_observed": total_parts,
        "target_scope_parts_with_printed_part_number": len(part_headers),
        "target_scope_parts_with_multiple_printed_number_fields": sum(count > 1 for count in part_headers.values()),
    }
    flags = ("revision_date_verified", "title_verified", "volume_reconciled", "declared_body_chapter_verified")
    outcome["identity_qualified"] = all(outcome[k] for k in flags) and len(part_headers) > 0
    return outcome


def arguments(parser):
    for name in ("protocol", "frame", "metadata", "transport", "xsd", "objects", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--authorization", required=True)


def run(args):
    need(args.authorization == ID_AUTH, "owner-local-four-only-identity-authorization-required")
    private_read(args.identity_v1, 1 << 20, IDENTITY_V1, permissions=False)
    inventory = receipts(args)
    rows = []
    for spec, pin in inventory:
        public = {key: spec[key] for key in ("edition_id", "title", "volume", "revision")}
        public.update(input_sha256=pin["sha256"], xml_bytes=pin["bytes"])
        try:
            public.update(identity(actual_volume(args.objects, spec, pin), spec))
        except Stop as failure:
            public.update(identity_qualified=False, stop_code=str(failure))
        rows.append(public)
    ready = all(record["identity_qualified"] for record in rows)
    return {
        "study": STUDY, "census": CENSUS, "phase": "commissioning",
        "status": "four-volume-identity-qualified" if ready else "identity-requires-review",
        "protocol_sha256": PROTOCOL, "frame_sha256": FRAME, "commissioning_metadata_sha256": METADATA,
        "commissioning_body_custody_sha256": TRANSPORT, "publisher_xsd_sha256": XSD,
        "previous_identity_stop_sha256": IDENTITY_V1,
        "identity_qualified_volumes": sum(row["identity_qualified"] for row in rows),
        "editions": rows, "content_comparisons_executed": False,
        "replication_xml_opened": False, "raw_or_candidate_content_exported": False,
    }


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    arguments(parser)
    parser.add_argument("--identity-v1", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    try:
        print(seal(args.output, run(args)))
    except (Stop, OSError, KeyError, ValueError, TypeError):
        raise SystemExit("E370 identity probe stopped before release at custody or XML structure.") from None
