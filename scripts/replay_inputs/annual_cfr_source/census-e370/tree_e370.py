"""CFR projection A using explicit ElementTree child and tail traversal."""
from collections import Counter
from xml.etree import ElementTree as ET

from contract_e370 import canonical, need
from shape_e370 import (CITATION_FIELDS, CITATION_ONLY, PATHS, PRESENTATION, Section,
                        canonical_shape, printed_part, printed_scope, printed_section)


def passive_page(node):
    return node.tag == "PRTPAGE" and not len(node) and not (node.text or "")


def plain(node):
    if passive_page(node):
        return ""
    return (node.text or "") + "".join(plain(child) + (child.tail or "") for child in node)


def structure(node):
    chunks, gathered = [], node.text or ""
    for child in node:
        if not passive_page(child):
            chunks.append(canonical(gathered))
            chunks.append(structure(child))
            gathered = child.tail or ""
        else:
            gathered += child.tail or ""
    chunks.append(canonical(gathered))
    return canonical_shape(node.tag, node.attrib.items(), chunks)


def all_plain_tags(node):
    return all(child.tag in PRESENTATION and
               (passive_page(child) if child.tag == "PRTPAGE" else all_plain_tags(child))
               for child in node)


def direct(node, names):
    return tuple(canonical(plain(child)) for child in node if child.tag in names)


def locate(root, path, ordinal):
    current = root
    for tag, n in zip(path[1:], ordinal[1:], strict=True):
        matches = [child for child in current if child.tag == tag]
        need(n < len(matches), "tree-identity-bound-chapter-path-missing")
        current = matches[n]
    return current


def section_record(node, spec, part, anchors, ambient, counts):
    counts["body_sections_seen"] += 1
    if any(child.tag == "RESERVED" for child in node):
        counts["reserved_or_removed_sections"] += 1
        return None
    if part is None or any(item is None for item in anchors):
        counts["section_with_unresolved_part_or_group_scope"] += 1
        return None
    key = printed_section(direct(node, {"SECTNO"}), direct(node, {"SUBJECT"}), True, part[0])
    if key is None:
        counts["unverified_printed_section_and_subject"] += 1
        return None
    fields = direct(node, CITATION_FIELDS)
    ps, other_prose, paragraph_index, other_index = [], [], 0, -1
    if node.text and canonical(node.text):
        other_prose.append((other_index, (("#TEXT",), canonical(node.text))))
        other_index -= 1
    for child in node:
        if not passive_page(child) and child.tag not in CITATION_ONLY | {"SECTNO", "SUBJECT"}:
            body = canonical(plain(child))
            if child.tag == "P":
                ps.append((paragraph_index, body, all_plain_tags(child)))
                label = paragraph_index
                paragraph_index += 1
            else:
                label = other_index
                other_index -= 1
            other_prose.append((label, (structure(child), body)))
        if child.tail and canonical(child.tail):
            other_prose.append((other_index, (("#TEXT",), canonical(child.tail))))
            other_index -= 1
    return Section(spec["title"], part[0], key[0], (("CHAPTER", spec["chapter"], spec["agency"]), *anchors),
                   key[1], structure(node), canonical(plain(node)), tuple(ps), fields, tuple(other_prose), ambient)


def extract(raw, anchor, spec):
    root = ET.fromstring(raw)
    chapter = locate(root, *anchor)
    records, counts = [], Counter()

    def from_part(node, part, ancestry, relative, inherited):
        here_citations = inherited + direct(node, CITATION_FIELDS)
        for child in node:
            if child.tag == "SECTION":
                result = section_record(child, spec, part, ancestry, here_citations, counts)
                if result is not None:
                    records.append(result)
            elif relative + (child.tag,) in PATHS:
                branch = printed_scope(child.tag, direct(child, {"HD", "SUBJECT"}))
                from_part(child, part, (*ancestry, branch), relative + (child.tag,), here_citations)

    def part(node, ancestry):
        counts["body_parts_seen"] += 1
        printed = printed_part(direct(node, {"HD", "PARTHD"}))
        if printed is None:
            counts["body_parts_without_one_printed_identifier"] += 1
        # The printed part heading is part of the stable scope.
        head = ("PART", *printed) if printed else None
        from_part(node, printed, (*ancestry, head), (), ())

    for body in chapter:
        if body.tag == "PART":
            part(body, ())
        elif body.tag == "SUBCHAP":
            scope = printed_scope("SUBCHAP", direct(body, {"HD", "SUBJECT"}))
            for child in body:
                if child.tag == "PART":
                    part(child, (scope,))
    return records, dict(counts)
