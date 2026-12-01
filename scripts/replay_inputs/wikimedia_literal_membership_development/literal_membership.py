"""Two narrow independent parsers for authored, explicitly named list sections."""

from collections import Counter
import re
from unicodedata import normalize


CLOSED_FRAME = re.compile(
    r"\{\{(?:(?i:disambig(?:uation)?|dab|hndis|geodis|TOC right|TOC left)"
    r"|(?i:short description)\|[^{}\[\]<>|]+)\}\}"
)
HEADING = re.compile(r"==[ \t]*([^=\[\]{}<>|&]+?)[ \t]*==")
LINK = re.compile(r"\*[ \t]+\[\[([^\[\]|]+)(?:\|([^\[\]|]+))?\]\]([^\[\]{}<>|&]*)")
EXCLUDED = {"see also", "references", "external links", "notes", "further reading", "bibliography", "sources"}
SPECIAL = {"__TOC__", "__NOTOC__", "__FORCETOC__"}


class Unresolved(ValueError):
    """An unsupported document boundary, section or source token."""


def key(value, title=False):
    text = normalize("NFC", value)
    if title:
        text = text.replace("_", " ")
    text = " ".join(text.split())
    if not text or (title and any(not ch.isalnum() and ch not in " .-(),'’" for ch in text)):
        raise Unresolved("unsupported_name")
    return text


def prepared(text):
    rows = text.split("\n")
    result = []
    for raw in rows:
        line = raw.rstrip(" \t\r")
        if line.lstrip().casefold().startswith("#redirect"):
            raise Unresolved("redirect_source")
        if line in SPECIAL or CLOSED_FRAME.fullmatch(line):
            line = ""
        if any(ch in line for ch in "{}<>") or "\0" in line or "<!--" in line or "-->" in line:
            raise Unresolved("unresolved_document_boundary")
        result.append(line)
    return result


def simple_prose(line):
    return bool(line) and not any(x in line for x in "[]{}<>|&") and not line.lstrip().startswith(("*", "#", ":", ";", "="))


def validate_link(target, display, tail):
    if display is not None and (not display.strip() or any(mark in display for mark in "{}<>|&#")):
        raise Unresolved("unsupported_display")
    if tail and (tail[0] not in " \t,.;:()-" or any(x in tail for x in "[]{}<>|&") or "''" in tail):
        raise Unresolved("unsupported_bullet_tail")
    return key(target, title=True)


def regex_parser(rows):
    headings = []
    for i, line in enumerate(rows):
        if not line.lstrip().startswith("="):
            continue
        if line.startswith("===") and line.endswith("==="):
            continue
        match = HEADING.fullmatch(line)
        if match is None:
            raise Unresolved("ambiguous_heading_boundary")
        headings.append((i, key(match.group(1))))
    sections = {}
    for j, (i, name) in enumerate(headings):
        if name.casefold() in EXCLUDED:
            continue
        if name in sections:
            raise Unresolved("duplicate_named_section")
        boundary = headings[j + 1][0] if j + 1 < len(headings) else len(rows)
        found = []
        try:
            for z in range(i + 1, boundary):
                ln = rows[z]
                if not ln.strip() or simple_prose(ln):
                    continue
                m = LINK.fullmatch(ln)
                if m is None:
                    raise Unresolved("unresolved_membership_line")
                found.append((z, m.start(1), m.end(1), validate_link(*m.groups())))
        except Unresolved:
            found = None
        sections[name] = found
    return sections


def manual_heading(line):
    trimmed = line.lstrip()
    if not trimmed.startswith("="):
        return None
    if line.startswith("===") and line.endswith("==="):
        return None
    if line != trimmed or not line.startswith("==") or not line.endswith("=="):
        raise Unresolved("ambiguous_heading_boundary")
    middle = line[2:-2]
    if any(ch in middle for ch in "=[]{ }<>|&".replace(" ", "")):
        raise Unresolved("ambiguous_heading_boundary")
    return key(middle)


def manual_link(line, row_number):
    if not line.startswith("*") or len(line) < 2 or line[1] not in "\t ":
        raise Unresolved("unsupported_bullet")
    i = 1
    while i < len(line) and line[i] in "\t ":
        i += 1
    if line[i:i + 2] != "[[":
        raise Unresolved("unsupported_bullet")
    start = i + 2
    end = start
    while end < len(line) and line[end] not in "[]|":
        end += 1
    cursor = end
    display = None
    if line[cursor:cursor + 1] == "|":
        cursor += 1
        display_start = cursor
        while cursor < len(line) and line[cursor] not in "[]|":
            cursor += 1
        display = line[display_start:cursor]
    if line[cursor:cursor + 2] != "]]":
        raise Unresolved("unclosed_bullet")
    target = validate_link(line[start:end], display, line[cursor + 2:])
    return row_number, start, end, target


def state_parser(rows):
    sections = {}
    section = None
    for i, line in enumerate(rows):
        name = manual_heading(line)
        if name is not None:
            section = name
            if section.casefold() in EXCLUDED:
                section = None
            elif section in sections:
                raise Unresolved("duplicate_named_section")
            else:
                sections[section] = []
        elif section is not None and sections[section] is not None:
            if not line.strip() or simple_prose(line):
                continue
            try:
                sections[section].append(manual_link(line, i))
            except Unresolved:
                sections[section] = None
    return sections


def paired_counts(left, right):
    counts = Counter(pairs_considered=1)
    section_maps = []
    for body in (left, right):
        maps = []
        for parse in (regex_parser, state_parser):
            try:
                maps.append(parse(prepared(body)))
            except Unresolved:
                maps.append(None)
        if maps[0] != maps[1]:
            counts["parser_disagreement_pairs"] += 1
            return counts
        section_maps.append(maps[0])
    if any(sections is None for sections in section_maps):
        counts["unresolved_document_pairs"] += 1
        return counts

    old, new = section_maps
    shared = set(old) & set(new)
    counts["unmatched_named_sections"] += len(set(old) ^ set(new))
    if not shared:
        counts["no_shared_named_section_pairs"] += 1
        return counts
    counts["pairs_with_shared_named_section"] += 1
    counts["shared_named_sections"] += len(shared)
    clean = changed = exact = False
    for name in shared:
        a, b = old[name], new[name]
        if a is None or b is None:
            counts["unresolved_shared_sections"] += 1
            continue
        a = {row[3] for row in a}
        b = {row[3] for row in b}
        if not a and not b:
            counts["empty_both_shared_sections"] += 1
            continue
        clean = True
        counts["qualified_named_sections"] += 1
        counts["retained_literal_memberships"] += len(a & b)
        if a == b:
            counts["unchanged_named_sections"] += 1
            continue
        changed = True
        counts["changed_named_sections"] += 1
        counts["additions_anchoring_prior_absence"] += len(b - a)
        counts["removals_anchoring_later_absence"] += len(a - b)
        if len(a) == 1 and len(b) == 2 and a < b:
            exact = True
            counts["exact_one_to_two_sections"] += 1
        elif len(a) == 2 and len(b) == 1 and b < a:
            exact = True
            counts["exact_two_to_one_sections"] += 1
        else:
            counts["other_roster_change_sections"] += 1
    counts["pairs_with_qualified_section"] += clean
    counts["pairs_with_changed_section"] += changed
    counts["pairs_with_exact_one_two_change"] += exact
    return counts
