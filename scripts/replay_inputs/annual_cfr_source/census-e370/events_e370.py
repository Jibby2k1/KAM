"""CFR projection B using Expat callbacks and an independent mixed-content stack."""
from collections import Counter
from dataclasses import dataclass, field
from xml.parsers import expat

from contract_e370 import canonical, need, Stop
from shape_e370 import (CITATION_FIELDS, CITATION_ONLY, PATHS, PRESENTATION, Section,
                        canonical_shape, printed_part, printed_scope, printed_section)


@dataclass(frozen=True)
class Captured:
    token: str
    props: tuple
    sequence: tuple

    def nodes(self):
        return [event for event in self.sequence if isinstance(event, Captured)]

    def passive_page(self):
        return self.token == "PRTPAGE" and not self.sequence

    def printed(self):
        if self.passive_page():
            return ""
        return "".join(event.printed() if isinstance(event, Captured) else event for event in self.sequence)

    def normalized_form(self):
        combined = []
        span = []
        for event in self.sequence:
            if isinstance(event, Captured):
                if not event.passive_page():
                    combined.extend((canonical("".join(span)), event.normalized_form()))
                    span.clear()
            else:
                span.append(event)
        combined.append(canonical("".join(span)))
        return canonical_shape(self.token, self.props, combined)

    def only_presentation(self):
        for event in self.nodes():
            if event.token not in PRESENTATION:
                return False
            if event.token == "PRTPAGE":
                if event.sequence:
                    return False
            elif not event.only_presentation():
                return False
        return True


@dataclass
class Entry:
    name: str
    path: tuple
    ordinal: tuple
    collect: bool
    attrs: tuple
    nested: Counter = field(default_factory=Counter)
    tape: list = field(default_factory=list)


def event_chapter(raw, anchor, passive):
    parser = expat.ParserCreate(namespace_separator="}")
    parser.SetParamEntityParsing(expat.XML_PARAM_ENTITY_PARSING_NEVER)
    parser.buffer_text = True
    stack, selected = [], []
    visited = 0

    def start(name, attrs):
        nonlocal visited
        visited += 1
        need(len(stack) < 72 and visited <= 700_000, "content-Expat-structural-cap-exceeded")
        if stack:
            outer = stack[-1]
            sibling = outer.nested[name]
            outer.nested[name] += 1
            path, ordinal = outer.path + (name,), outer.ordinal + (sibling,)
        else:
            need(name == "CFRDOC", "content-Expat-root-changed")
            path, ordinal = (name,), (0,)
        take = (path, ordinal) == anchor or bool(stack and stack[-1].collect)
        stack.append(Entry(name, path, ordinal, take, tuple(sorted(attrs.items()))))

    def content(text):
        if stack and stack[-1].collect:
            tape = stack[-1].tape
            if tape and isinstance(tape[-1], str):
                tape[-1] += text
            else:
                tape.append(text)

    def end(name):
        need(stack and stack[-1].name == name, "content-Expat-event-stack-mismatch")
        entry = stack.pop()
        if entry.collect:
            node = Captured(name, entry.attrs, tuple(entry.tape))
            if (entry.path, entry.ordinal) == anchor:
                selected.append(node)
            else:
                need(stack and stack[-1].collect, "content-Expat-lost-anchored-parent")
                stack[-1].tape.append(node)

    def doctype(name, system, _public, internal):
        need(passive and name == "CFRDOC" and system and not internal, "content-Expat-nonpassive-DTD")

    def forbidden(*_):
        raise Stop("content-Expat-entity-processing-forbidden")

    parser.StartElementHandler = start
    parser.EndElementHandler = end
    parser.CharacterDataHandler = content
    parser.StartDoctypeDeclHandler = doctype
    parser.EntityDeclHandler = forbidden
    parser.UnparsedEntityDeclHandler = forbidden
    parser.ExternalEntityRefHandler = forbidden
    parser.SkippedEntityHandler = forbidden
    try:
        parser.Parse(raw, True)
    except expat.ExpatError:
        raise Stop("content-Expat-malformed-XML") from None
    need(not stack and len(selected) == 1, "content-Expat-anchored-chapter-not-unique")
    return selected[0]


def texts(elements, tags):
    return tuple(canonical(event.printed()) for event in elements if event.token in tags)


def extract(raw, anchor, passive, spec):
    chapter = event_chapter(raw, anchor, passive)
    hierarchy = [(node, ()) for node in chapter.nodes() if node.token == "PART"]
    for item in chapter.nodes():
        if item.token == "SUBCHAP":
            header = printed_scope("SUBCHAP", texts(item.nodes(), {"HD", "SUBJECT"}))
            hierarchy.extend((nested, (header,)) for nested in item.nodes() if nested.token == "PART")
    records, counts = [], Counter()
    for part_node, subchapter in hierarchy:
        counts["body_parts_seen"] += 1
        part = printed_part(texts(part_node.nodes(), {"HD", "PARTHD"}))
        if part is None:
            counts["body_parts_without_one_printed_identifier"] += 1
        branch = ("PART", *part) if part else None
        frontier = [(part_node, (*subchapter, branch), (), ())]
        while frontier:
            parent, lineage, relative, before = frontier.pop()
            ambient = before + texts(parent.nodes(), CITATION_FIELDS)
            eligible_children = []
            for e in parent.nodes():
                if e.token != "SECTION":
                    if relative + (e.token,) in PATHS:
                        tag = printed_scope(e.token, texts(e.nodes(), {"HD", "SUBJECT"}))
                        eligible_children.append((e, (*lineage, tag), relative + (e.token,), ambient))
                    continue
                counts["body_sections_seen"] += 1
                parts = e.nodes()
                if any(x.token == "RESERVED" for x in parts):
                    counts["reserved_or_removed_sections"] += 1
                    continue
                if part is None or None in lineage:
                    counts["section_with_unresolved_part_or_group_scope"] += 1
                    continue
                identity = printed_section(texts(parts, {"SECTNO"}), texts(parts, {"SUBJECT"}), True, part[0])
                if identity is None:
                    counts["unverified_printed_section_and_subject"] += 1
                    continue
                paragraphs, prose = [], []
                other_slot = -1
                for section_child in e.sequence:
                    if not isinstance(section_child, Captured):
                        text = canonical(section_child)
                        if text:
                            prose.append((other_slot, (("#TEXT",), text)))
                            other_slot -= 1
                        continue
                    if section_child.passive_page() or section_child.token in CITATION_ONLY | {"SECTNO", "SUBJECT"}:
                        continue
                    text = canonical(section_child.printed())
                    if section_child.token == "P":
                        slot = len(paragraphs)
                        paragraphs.append((slot, text, section_child.only_presentation()))
                    else:
                        slot = other_slot
                        other_slot -= 1
                    prose.append((slot, (section_child.normalized_form(), text)))
                records.append(Section(spec["title"], part[0], identity[0],
                    (("CHAPTER", spec["chapter"], spec["agency"]), *lineage), identity[1],
                    e.normalized_form(), canonical(e.printed()), tuple(paragraphs), texts(parts, CITATION_FIELDS),
                    tuple(prose), ambient))
            frontier.extend(reversed(eligible_children))
    return records, dict(counts)
