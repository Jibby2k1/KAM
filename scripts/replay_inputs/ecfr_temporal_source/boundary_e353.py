"""Offline generated boundary for a future verified eCFR projection.

This file describes the proposed normalized wire. It does not parse or fetch the native API.
"""
from dataclasses import dataclass
from datetime import date, timedelta
from hashlib import sha256
import json
import re
import unicodedata


FRAMES = {
    "commissioning": ((34, "668", 2020), (34, "668", 2022), (47, "54", 2020), (47, "54", 2022)),
    "replication": tuple((t, p, y) for t, p in ((7, "210"), (42, "435"), (49, "575")) for y in (2023, 2025)),
}
MAX_METADATA_PAGES_PER_FRAME = 3
MAX_METADATA_PAGE_BYTES = 256 * 1024
MAX_METADATA_TOTAL_BYTES = 8 * 1024**2
MAX_SNAPSHOT_BYTES = 2 * 1024**2
MAX_SNAPSHOT_REQUESTS = 20
MAX_SNAPSHOT_TOTAL_BYTES = 32 * 1024**2
PART = re.compile(r"[0-9]{1,5}[A-Za-z]?")
SECTION = re.compile(r"[0-9]{1,5}\.[0-9]+[A-Za-z0-9-]*")
SHA = re.compile(r"[0-9a-f]{64}")


def require(condition, label):
    if not condition:
        raise ValueError(label)


def iso_day(raw):
    require(type(raw) is str, "invalid_day_type")
    value = date.fromisoformat(raw)
    require(raw == value.isoformat(), "invalid_exact_iso_day")
    return value


def norm_text(value):
    require(type(value) is str, "invalid_source_text")
    result = " ".join(unicodedata.normalize("NFC", value).split())
    require(bool(result), "empty_source_text")
    return result


def is_sha(value):
    return type(value) is str and SHA.fullmatch(value) is not None


@dataclass(frozen=True, order=True)
class Key:
    title: int
    part: str
    section: str

    def __post_init__(self):
        require(type(self.title) is int and 1 <= self.title <= 50
                and PART.fullmatch(self.part) and SECTION.fullmatch(self.section)
                and self.section.split(".", 1)[0] == self.part,
                "invalid_or_off_scope_section_address")


@dataclass(frozen=True)
class Event:
    key: Key
    issue: date
    amendment: date
    substantive: bool
    removed: bool
    source_document_sha256: str | None = None
    source_effective: date | None = None
    source_publication: date | None = None

    def __post_init__(self):
        require(type(self.issue) is date and type(self.amendment) is date
                and type(self.substantive) is bool and type(self.removed) is bool,
                "incomplete_editorial_version_fields")
        dates_or_unqualified = ((self.source_effective is None and self.source_publication is None)
                                or (type(self.source_effective) is date and type(self.source_publication) is date))
        require(dates_or_unqualified
                and (self.source_document_sha256 is None or is_sha(self.source_document_sha256))
                and (self.source_effective is None or self.source_document_sha256 is not None
                     and self.source_publication <= min(self.source_effective, self.issue)),
                "unattributed_source_effective_metadata")


@dataclass(frozen=True)
class ProjectedPage:
    page: int
    response_bytes: int
    publisher_total: int
    proved_complete_final_page: bool
    events: tuple


def complete_metadata(pages, frame):
    """Input is a verified projection with explicit completeness; no API schema is assumed."""
    title, part, year = frame
    require(1 <= len(pages) <= MAX_METADATA_PAGES_PER_FRAME, "page_budget_or_missing")
    require(all(p.page == i and 0 < p.response_bytes <= MAX_METADATA_PAGE_BYTES
                and p.proved_complete_final_page is (i == len(pages))
                and type(p.publisher_total) is int and p.publisher_total == pages[0].publisher_total
                for i, p in enumerate(pages, 1)),
            "unproven_pagination_scope_or_budget")
    entries = tuple(e for p in pages for e in p.events)
    require(len(entries) == pages[0].publisher_total, "complete_publisher_total_not_reconciled")
    require(all(e.key.title == title and e.key.part == part and e.issue.year == year for e in entries),
            "versioner_response_scope_changed")
    seen = {}
    conflicts = set()
    duplicate_count = 0
    for entry in entries:
        id_ = (entry.key, entry.issue)
        if id_ not in seen:
            seen[id_] = entry
            continue
        if entry == seen[id_]:
            duplicate_count += 1
        else:
            conflicts.add(id_)
    unique = tuple(entry for ident, entry in sorted(seen.items()) if ident not in conflicts)
    return unique, duplicate_count, frozenset(conflicts)


def select_issue(events):
    by_issue = {}
    for event in events:
        if event.substantive and not event.removed:
            by_issue.setdefault(event.issue, set()).add(event.key)
    return min(by_issue, key=lambda day: (-len(by_issue[day]), day)) if by_issue else None


@dataclass(frozen=True)
class Section:
    key: Key
    subpart: str
    heading: str
    paragraphs: tuple
    complete_payload_sha256: str
    document_sha256: str | None = None

    def __post_init__(self):
        require(type(self.subpart) is str and self.heading == norm_text(self.heading)
                and type(self.paragraphs) is tuple and len(self.paragraphs) > 0
                and all(p == norm_text(p) for p in self.paragraphs)
                and is_sha(self.complete_payload_sha256)
                and (self.document_sha256 is None or is_sha(self.document_sha256)),
                "incomplete_snapshot_section")


@dataclass(frozen=True)
class Capture:
    title: int
    part: str
    retained_date: date
    returned_bytes: int
    complete_part: bool
    whole_sha256: str
    sections: tuple


def images(old, new, issue):
    for item in (old, new):
        require(item.complete_part is True and 0 < item.returned_bytes <= MAX_SNAPSHOT_BYTES
                and is_sha(item.whole_sha256), "incomplete_or_out_of_budget_snapshot")
    require(old.retained_date == issue - timedelta(days=1) and new.retained_date == issue
            and (old.title,old.part) == (new.title,new.part),
            "snapshot_dates_or_scope_mismatch")
    out = []
    for item in (old,new):
        material = {}
        for s in item.sections:
            require((s.key.title,s.key.part) == (old.title,old.part) and s.key not in material,
                    "duplicate_or_foreign_snapshot_section")
            material[s.key] = s
        out.append(material)
    return tuple(out)


def changed_and_stable(old, new, issue, events, conflicts):
    left, right = images(old,new,issue)
    today = {e.key: e for e in events if e.issue == issue}
    blocked = {key for key, day in conflicts if day == issue}
    changed, stable = {}, {}
    for key in sorted(set(left) & set(right)):
        a, b = left[key],right[key]
        if key in blocked or a.subpart != b.subpart:
            continue
        e = today.get(key)
        change = (a.heading != b.heading, a.paragraphs != b.paragraphs)
        if e is not None and e.substantive and not e.removed and any(change):
            changed[key] = change
        if e is None and not any(change) and a.complete_payload_sha256 == b.complete_payload_sha256:
            stable[key] = b
    return changed, stable


def class_width(text_len):
    return 0 if text_len < 128 else 1 if text_len < 512 else 2 if text_len < 2048 else 3


def typed_shams(target, stable, target_action_ids):
    width = len(target.heading) + sum(map(len, target.paragraphs))
    matches = []
    for sham in stable.values():
        other = len(sham.heading) + sum(map(len, sham.paragraphs))
        if (sham.key != target.key and sham.subpart == target.subpart
                and len(sham.paragraphs) == len(target.paragraphs) and class_width(other) == class_width(width)
                and sham.document_sha256 not in target_action_ids):
            matches.append((abs(width - other),sham.key))
    return tuple(k for _, k in sorted(matches))


def lookup(rows, key, issue_cutoff, effective_cutoff=None):
    """Return the latest eligible retained edition by issue date, or typed absence.

    Source-qualified effective reads require complete unambiguous effective attribution
    for all otherwise issue-eligible rows of the key.
    """
    selected = [(ev, value) for ev, value in rows if ev.key == key and ev.issue <= issue_cutoff]
    require(len({e.issue for e,_ in selected}) == len(selected), "ambiguous_same_day_history")
    if effective_cutoff is not None:
        require(all(e.source_effective is not None for e,_ in selected),
                "effective_scope_not_source_qualified")
        selected = [(e, v) for e, v in selected if e.source_effective <= effective_cutoff]
    if not selected:
        return None
    e, v = max(selected, key=lambda pair: pair[0].issue)
    return None if e.removed else v


def payload_hash(value):
    return sha256(json.dumps(value,ensure_ascii=True,sort_keys=True,separators=(",",":")).encode()).hexdigest()
