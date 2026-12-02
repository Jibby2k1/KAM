"""Shared frozen CFR projection vocabulary and conservative numeric/citation grammar."""
from dataclasses import dataclass
import re

from contract_e370 import PART_ID, canonical


PRESENTATION = {"E", "PRTPAGE"}
CITATION_FIELDS = {"CITA", "SOURCE"}
CITATION_ONLY = CITATION_FIELDS | {"AUTH", "SECAUTH", "PARAUTH"}
HEADING = {"HD", "PARTHD", "SUBJECT"}
PATHS = {(), ("SUBPART",), ("SUBJGRP",), ("SUBPART", "SUBJGRP")}
SECTNO = re.compile(r"(?:§\s*|Sec(?:tion)?\.?\s+)?([0-9]+[A-Za-z]?\.[0-9]+[A-Za-z]?(?:-[0-9]+[A-Za-z]?)?)\Z", re.I)
SECTION_PLACEHOLDER = re.compile(r"\[?\s*(?:Reserved|Removed|Redesignated|Omitted)(?:\s*\])?\.?\Z", re.I)
MARKER = re.compile(r"^(\([A-Za-z0-9]+\)(?:\s*\([A-Za-z0-9]+\))*)")
DIGIT_RUN = re.compile(r"[0-9]+(?:[.,][0-9]+)*")
DECIMAL = re.compile(r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]{1,2})?\Z")
WORD_UNIT = re.compile(r"\s+(percent|hours?|days?|months?|years?)\b", re.I)
PERCENT_SIGN = re.compile(r"\s*(%)")
FIRST_SIGN = re.compile(r"[$]?\s*[+\-−–—±]\s*\Z")
RANGE_AFTER = re.compile(r"\s*(?:[\-−–—]\s*(?:[$]|\d)|(?:to|through|and|or)\s+(?:[$]|[^\W_]))", re.I)
NUMBER_WORDS = r"zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million|billion"
WORD_ALTERNATIVE = re.compile(
    rf"\b(?:or|through|to|and)\s+(?:about\s+)?(?:{NUMBER_WORDS})(?:[\s-]+(?:{NUMBER_WORDS}))*"
    r"(?:\s+(?:dollars?|percent|hours?|days?|months?|years?))?\b", re.I)
BEFORE_ALTERNATIVE = re.compile(rf"\b(?:{NUMBER_WORDS})(?:[\s-]+(?:{NUMBER_WORDS}))*"
                                r"(?:\s+(?:dollars?|percent|hours?|days?|months?|years?))?"
                                r"\s+(?:or|to|through|and)\s*\$?\s*\Z", re.I)
FR_MARK = r"(?:F\.?\s*R\.?|Fed\.\s+Reg\.|Federal Register)"
FR_START = re.compile(rf"(?<![\w.,])([1-9][0-9]{{0,2}})\s+{FR_MARK}(?!\w)", re.I)
FR_PAGE = re.compile(r"\s+([1-9][0-9]*(?:,[0-9]{3})*)(?![0-9,]\d)")
FR_SUFFIX = re.compile(r"\s*(?:[-–—]\s*[0-9]|,\s*[0-9]+(?=\s*(?:[;,)\].]|\Z))|\band\s+[0-9])", re.I)
FR_SENTINEL = re.compile(rf"(?<!\w){FR_MARK}\s+[0-9]", re.I)


@dataclass(frozen=True)
class Section:
    title: int
    part: str
    section: str
    ancestry: tuple
    subject: str
    # Complete canonical section representation, except passive official page markers.
    shape: tuple
    plain: str
    # Direct P records in printed order. The last bool records the plain allowlist.
    paragraphs: tuple
    fields: tuple
    other_prose: tuple
    ambient_fields: tuple

    @property
    def key(self):
        return self.title, self.part, self.section, self.ancestry, self.subject

    @property
    def locator(self):
        return self.title, self.part, self.section


@dataclass(frozen=True)
class Numeric:
    marker: str
    literal_unit: str
    unit_class: str
    value_hundredths: int
    decimal: str
    before: str
    after: str
    plain: str
    index: int

    @property
    def masked(self):
        return self.before, self.after


def printed_part(texts):
    matches = sorted({text for text in texts if PART_ID.fullmatch(text)})
    numbers = {PART_ID.fullmatch(text)[1] for text in matches}
    return ((next(iter(numbers)), tuple(matches)) if len(numbers) == 1 else None)


def printed_scope(name, headings):
    if name in ("SUBCHAP", "SUBPART"):
        prefix = "Subchapter" if name == "SUBCHAP" else "Subpart"
        candidates = [h for h in headings if re.fullmatch(prefix + r"\s+[A-Za-z0-9]+"
                     r"(?:\s*[—–:,-]\s*.*)?", h, flags=re.I)]
    else:
        candidates = [h for h in headings if h and not SECTION_PLACEHOLDER.fullmatch(h)]
    unique = tuple(sorted(set(candidates)))
    return (name, unique[0]) if len(unique) == 1 else None


def printed_section(no, subject, active, part):
    if not active or len(no) != 1 or len(subject) != 1 or not subject[0] or SECTION_PLACEHOLDER.fullmatch(subject[0]):
        return None
    sec = SECTNO.fullmatch(no[0])
    if not sec or sec[1].split(".", maxsplit=1)[0] != part:
        return None
    return sec[1], subject[0]


def canonical_shape(tag, attrs, mixed):
    # Both independent extractors construct ordered events with the same output
    # contract. Maintain a text slot immediately on either side of any markup.
    return tag, tuple(sorted(attrs)), tuple(mixed)


def child_scope_tokens(nodes):
    return tuple(node for node in nodes if node is not None)


def numeric(plain, marker, index):
    lead = MARKER.match(plain)
    offset = lead.end() if lead else 0
    body = plain[offset:]
    marks = list(DIGIT_RUN.finditer(body))
    if len(marks) != 1 or any(c.isnumeric() and c not in "0123456789" for c in body):
        return None
    match = marks[0]
    literal, begin, end = match[0], match.start(), match.end()
    before, after = body[:begin], body[end:]
    if not DECIMAL.fullmatch(literal) or len(literal.replace(",", "").split(".")[0]) > 12:
        return None
    if (before and (before[-1].isalnum() or before[-1] in "_.%") or
            after and (after[0].isalnum() or after[0] in "_$" or re.match(r",[0-9]|[.][0-9]", after))):
        return None
    if FIRST_SIGN.search(before.rstrip("$ ").rstrip()) or before.rstrip().endswith(("+", "-", "−", "–", "—", "±")):
        return None
    dollar = re.search(r"(?<!\w)\$\s*\Z", before)
    percent = PERCENT_SIGN.match(after)
    unit = WORD_UNIT.match(after)
    if dollar:
        if re.search(r"[\-−+±]\s*\Z", before[:dollar.start()]) or percent or unit:
            return None
        kind, text_unit, rest = "amount", "$", after
    elif percent:
        kind, text_unit, rest = "percentage", "%", after[percent.end():]
    elif unit:
        text_unit, rest = unit[1], after[unit.end():]
        kind = "percentage" if text_unit.casefold() == "percent" else "duration"
    else:
        return None
    if (WORD_ALTERNATIVE.search(rest[:80]) or BEFORE_ALTERNATIVE.search(before) or
            RANGE_AFTER.match(rest) and re.match(r"\s*[-−–—]", rest)):
        return None
    if re.search(r"(?:^|\s)\[\s*$", before) or re.match(r"\s*\]", rest):
        return None
    main, _, decimal = literal.replace(",", "").partition(".")
    value = int(main) * 100 + int(decimal.ljust(2, "0") or "00")
    if value <= 0:
        return None
    return Numeric(marker, text_unit, kind, value, literal, plain[:offset+begin],
                   plain[offset+end:], plain, index)


def candidates(section):
    locators = []
    for p in section.paragraphs:
        index, flat, eligible = p
        leading = MARKER.match(flat)
        label = re.sub(r"\s+", "", leading[1]) if leading else ("" if len(section.paragraphs) == 1 else None)
        locators.append((index, flat, eligible, label))
    multiplicity = {}
    for _, _, _, label in locators:
        multiplicity[label] = multiplicity.get(label, 0) + 1
    numbers = {}
    for index, full, eligible, label in locators:
        if eligible and label is not None and multiplicity[label] == 1 and not SECTION_PLACEHOLDER.fullmatch(full):
            proposal = numeric(full, label, index)
            if proposal is not None:
                numbers[label] = proposal
    return numbers


def fr_citations(fields):
    """Return only explicit single Federal Register volume/page pairs, with ambiguity."""
    citations = set()
    ambiguous = False
    for field in fields:
        marks = list(FR_START.finditer(field))
        if FR_SENTINEL.search(field) and not marks:
            ambiguous = True
        for mark in marks:
            after = field[mark.end():]
            page = FR_PAGE.match(after)
            if not page:
                ambiguous = True
                continue
            literal = page[1]
            if ("," in literal and not re.fullmatch(r"[1-9][0-9]{0,2}(?:,[0-9]{3})+", literal)
                    or not 0 < int(literal.replace(",", "")) <= 999_999
                    or FR_SUFFIX.match(after[page.end():])):
                ambiguous = True
                continue
            citations.add((int(mark[1]), int(literal.replace(",", ""))))
    return citations, ambiguous


def other_prose_key(section, number):
    return tuple((slot, shape) for slot, shape in section.other_prose if slot != number.index)


def whole_body_number_count(section, number):
    count = 0
    for slot, text, _ in section.paragraphs:
        if slot == number.index:
            count += 1
        else:
            lead = MARKER.match(text)
            count += len(DIGIT_RUN.findall(text[lead.end():] if lead else text))
    return count + sum(len(DIGIT_RUN.findall(shape[1])) for slot, shape in section.other_prose if slot < 0)
