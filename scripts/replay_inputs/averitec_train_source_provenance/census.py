#!/usr/bin/env python3
"""Count structural support in the official training metadata without exporting examples."""

import argparse
from collections import Counter, defaultdict
from datetime import date
from itertools import combinations, product
import json
from pathlib import Path
import re
from typing import NamedTuple
import unicodedata
from urllib.parse import parse_qsl, urlencode, urlsplit

from acquire_train import BASE, protocol, require, sha256


LABELS = ("Supported", "Refuted", "Not Enough Evidence", "Conflicting Evidence/Cherrypicking")
ARCHIVE_PATH = re.compile(r"^/web/(\d{14})(?:[a-z]+_)?/(https?://[^\s]+)$", re.IGNORECASE)
TRACKERS = {"fbclid", "gclid", "mc_cid", "mc_eid"}


class Answer(NamedTuple):
    text: str
    type_: str
    page: str
    host: str
    archive_day: date | None


class Claim(NamedTuple):
    text: str
    label: str
    day: date | None
    headline_pages: frozenset[str]
    answers: tuple[Answer, ...]
    reannotated: bool


def normalized(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split()) if isinstance(value, str) else ""


def label_key(value):
    return re.sub(r"[^a-z]", "", normalized(value))


def parse_date(value):
    if not isinstance(value, str):
        return None
    digits = value.strip()
    dmy = re.fullmatch(r"(\d{1,2})-(\d{1,2})-(\d{4})", digits)
    if dmy:
        digits = "-".join((dmy[3], dmy[2].zfill(2), dmy[1].zfill(2)))
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", digits):
        try:
            return date.fromisoformat(digits)
        except ValueError:
            return None
    return None


def url_identity(value):
    if not isinstance(value, str) or not value.strip():
        return "", "", None
    try:
        parsed = urlsplit(value.strip())
        archive_day = None
        if parsed.hostname == "web.archive.org":
            embedded = parsed.path + ("?" + parsed.query if parsed.query else "")
            match = ARCHIVE_PATH.fullmatch(embedded)
            if not match:
                return "", "", None
            ts = match[1]
            archive_day = parse_date(ts[:4] + "-" + ts[4:6] + "-" + ts[6:8])
            parsed = urlsplit(match[2])
        if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username or parsed.password:
            return "", "", None
        host = parsed.hostname.removeprefix("www.").rstrip(".")
        port = parsed.port
        authority = host if port in (None, 80 if parsed.scheme == "http" else 443) else f"{host}:{port}"
        pairs = [
            (key, item) for key, item in parse_qsl(parsed.query, keep_blank_values=True)
            if not key.casefold().startswith("utm_") and key.casefold() not in TRACKERS
        ]
        query = "?" + urlencode(pairs) if pairs else ""
        return authority + parsed.path.removesuffix("/") + query, host, archive_day
    except ValueError:
        return "", "", None


def unique_fields(items):
    value = dict(items)
    require(len(value) == len(items), "duplicate annotation field")
    return value


def claims(raw, expected):
    records = json.loads(raw, object_pairs_hook=unique_fields)
    require(isinstance(records, list) and expected["row_count_min"] <= len(records) <= expected["row_count_max"],
            "training row count outside registered interval")
    diagnostics = Counter()
    output = []
    aliases = {label_key(label): label for label in LABELS}
    for record in records:
        label = aliases.get(label_key(record.get("label")))
        claim = normalized(record.get("claim"))
        require(label in LABELS, "unknown training verdict")
        diagnostics["blank_normalized_claim"] += not bool(claim)
        require(type(record.get("required_reannotation")) is bool, "unexpected reannotation flag")
        questions = record.get("questions")
        require(isinstance(questions, list), "unexpected question schema")
        day = parse_date(record.get("claim_date"))
        if day is None:
            diagnostics["date_unparsed" if record.get("claim_date") else "date_missing"] += 1
        headline_pages = frozenset(
            page for field in ("original_claim_url", "cached_original_claim_url", "fact_checking_article")
            if (page := url_identity(record.get(field))[0])
        )
        answers = []
        for question in questions:
            require(isinstance(question.get("answers"), list), "unexpected answers schema")
            for answer in question["answers"]:
                kind = normalized(answer.get("answer_type"))
                page, host, archive_day = url_identity(answer.get("source_url"))
                cached_page, cached_host, cached_day = url_identity(answer.get("cached_source_url"))
                diagnostics["answers"] += 1
                diagnostics["answer_without_source_identity"] += not bool(page or cached_page)
                diagnostics["answers_with_disagreeing_source_and_archive_identities"] += bool(
                    page and cached_page and page != cached_page
                )
                if not page:
                    page, host, archive_day = cached_page, cached_host, cached_day
                elif cached_page == page and cached_day is not None:
                    archive_day = min(archive_day, cached_day) if archive_day else cached_day
                answers.append(Answer(normalized(answer.get("answer")), kind, page, host, archive_day))
        output.append(Claim(claim, label, day, headline_pages, tuple(answers),
                            record["required_reannotation"]))
    return output, diagnostics


def components(rows, evidence_hosts=False):
    parents = list(range(len(rows)))

    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    seen = {}
    for i, row in enumerate(rows):
        keys = [("claim", row.text)] if row.text else []
        keys.extend(("page", page) for page in row.headline_pages)
        keys.extend(("page", answer.page) for answer in row.answers if answer.page)
        if evidence_hosts:
            keys.extend(("host", answer.host) for answer in row.answers if answer.host)
        for key in keys:
            parents[find(seen.setdefault(key, i))] = find(i)
    return [find(i) for i in range(len(rows))]


def sizes(families):
    counts = Counter(families)
    return {"components": len(counts), "largest_rows": max(counts.values()), "singletons": sum(x == 1 for x in counts.values())}


def evidence_sets(rows):
    return [frozenset(answer.page for answer in row.answers if answer.page) for row in rows]


def conflict_candidates(row):
    extracts = [a for a in row.answers if a.type_ == "extractive" and a.page and a.host and a.text]
    source_pair = False
    archived = False
    early = False
    for a, b in combinations(extracts, 2):
        if a.page != b.page and a.host != b.host and a.text != b.text:
            source_pair = True
            if a.archive_day and b.archive_day:
                archived = True
                if row.day and a.archive_day <= row.day and b.archive_day <= row.day:
                    early = True
    return source_pair, archived, early


def pairs_by_group(groups, rows, same_claim, pages):
    pairs = set()
    for indices in groups.values():
        pos = [i for i in indices if rows[i].label == LABELS[0]]
        neg = [i for i in indices if rows[i].label == LABELS[1]]
        for i, j in product(pos, neg):
            if rows[i].text and rows[j].text and (rows[i].text == rows[j].text) == same_claim and (not same_claim or pages[i] and pages[j]):
                pairs.add((i, j))
    return pairs


def analyze(rows, diagnostics, thresholds):
    families, host_families = components(rows), components(rows, evidence_hosts=True)
    pages = evidence_sets(rows)
    claim_groups = defaultdict(list)
    evidence_groups = defaultdict(list)
    by_label = defaultdict(list)
    for i, row in enumerate(rows):
        if row.text:
            claim_groups[row.text].append(i)
        by_label[row.label].append(i)
        for page in pages[i]:
            evidence_groups[page].append(i)
    conflicts = by_label[LABELS[-1]]
    flags = {i: conflict_candidates(rows[i]) for i in conflicts}
    base = [i for i in flags if flags[i][0]]
    archived = [i for i in flags if flags[i][1]]
    early = [i for i in flags if flags[i][2]]
    same_claim = pairs_by_group(claim_groups, rows, True, pages)
    distinct_claim_shared_page = pairs_by_group(evidence_groups, rows, False, pages)

    def diff_days(i, j):
        return rows[i].day is not None and rows[j].day is not None and rows[i].day != rows[j].day

    temporal = {(i, j) for i, j in same_claim if diff_days(i, j)}
    temporal_overlap = {(i, j) for i, j in distinct_claim_shared_page if diff_days(i, j)}

    def row_summary(indices):
        return {"rows": len(indices), "components": len({families[i] for i in indices}),
                "components_with_host_grouping": len({host_families[i] for i in indices})}

    def pair_summary(pairs):
        require(all(families[i] == families[j] for i, j in pairs), "paired source component contradiction")
        return {"pairs": len(pairs), "components": len({families[i] for i, _ in pairs})}

    base_summary = row_summary(base)
    archive_summary = row_summary(archived)
    time_summary = pair_summary(temporal)
    all_valid_answers = [a for row in rows for a in row.answers if a.page]
    out = {
        "training_rows": len(rows),
        "verdicts": {
            label: row_summary(by_label[label])
            | {"known_claim_dates": sum(rows[i].day is not None for i in by_label[label]),
               "reannotated": sum(rows[i].reannotated for i in by_label[label]),
               "at_least_one_source_page": sum(bool(pages[i]) for i in by_label[label])}
            for label in LABELS
        },
        "annotation_metadata_diagnostics": dict(diagnostics),
        "unique_normalized_claims": len(claim_groups),
        "unique_evidence_pages": len(evidence_groups),
        "unique_normalized_evidence_hosts": len({a.host for a in all_valid_answers}),
        "matching_archived_answers": sum(a.archive_day is not None for a in all_valid_answers),
        "exact_claim_page_components": sizes(families),
        "with_shared_evidence_host_components": sizes(host_families),
        "conflict_verdict_structural_candidates": {
            "distinct_extractive_text_and_origin_page_hosts": base_summary,
            "also_two_matching_archive_captures": archive_summary,
            "also_two_captures_by_claim_date": row_summary(early),
            "semantically_reviewed_opposite_stance_pairs": 0,
        },
        "same_normalized_claim_supported_refuted_nonempty_sources": pair_summary(same_claim),
        "same_normalized_claim_distinct_dates": {
            "all": time_summary,
            "changed_source_page_set": pair_summary({(i, j) for i, j in temporal if pages[i] != pages[j]}),
            "shared_source_page": pair_summary({(i, j) for i, j in temporal if pages[i] & pages[j]}),
        },
        "distinct_normalized_claim_shared_source_supported_refuted": {
            "all": pair_summary(distinct_claim_shared_page), "known_distinct_dates": pair_summary(temporal_overlap),
        },
        "thresholds": {
            "conflict_candidate_volume": base_summary["components"] >= thresholds["conflict_families_with_distinct_hosts_and_extracts_for_review"],
            "conflict_cached_volume": archive_summary["components"] >= thresholds["conflict_families_with_two_matching_archive_captures_for_review"],
            "temporal_same_claim_volume": time_summary["components"] >= thresholds["distinct_date_same_claim_opposite_verdict_families_for_time_study"],
        },
    }
    return out


def main():
    arguments = argparse.ArgumentParser()
    arguments.add_argument("--train", type=Path, required=True)
    arguments.add_argument("--output", type=Path, required=True)
    args = arguments.parse_args()
    plan, commitment = protocol()
    amendment = (BASE / "schema-amendment.json").read_bytes()
    amendment_sha = json.loads((BASE / "schema-amendment-lock.json").read_bytes())["amendment_sha256"]
    require(sha256(amendment) == amendment_sha and json.loads(amendment)["parent_protocol_sha256"] == commitment,
            "schema amendment lock mismatch")
    acquired = json.loads((BASE / "acquisition-receipt.json").read_bytes())
    raw = args.train.read_bytes()
    require(acquired["protected_annotation_members_requested"] == acquired["evidence_pages_requested"] == 0,
            "wrong source acquisition scope")
    require(acquired["protocol_sha256"] == commitment and acquired["member_sha256"] == sha256(raw),
            "training input does not match frozen receipt")
    rows, diagnostics = claims(raw, plan["bounds"])
    out = {
        "scope": "Official train-only private annotated source metadata. No claims, raw labels, evidence pages or model outcomes exported.",
        "member_sha256": acquired["member_sha256"],
        "protocol_sha256": commitment,
        "schema_amendment_sha256": amendment_sha,
        "counts": analyze(rows, diagnostics, plan["admission"]["decision_thresholds"]),
    }
    with args.output.open("x") as f:
        f.write(json.dumps(out, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
