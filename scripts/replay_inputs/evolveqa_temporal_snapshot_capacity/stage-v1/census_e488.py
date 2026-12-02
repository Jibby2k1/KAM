"""Owner-local count-only census for two pinned evolveQA AWS snapshots."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, datetime
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import unicodedata

STUDY = "e488-evolveqa-aws-cutoff-census-v1"
HOST = "raw.githubusercontent.com"
PROJECT = "amazon-science/evolveQA"
REVISION = "2deea4042935b44b06c19c6dfed19ce25d928887"
PROSPECT = "8b08fb4e426d90ddf98cd437e49876a7c8dee9446a792b57794d203b669fe480"
SOURCE_LOCK = "46dc1b7c1698cdf8b31b08878915b2c01bc3b078747de4398a5e5a008a8b882c"
MANIFEST = "E488_STAGE.sha256"
ROOT = Path(__file__).resolve().parent
RECORD_KEYS = {"question_id", "recent_answer_date", "entity_name", "concept_name",
               "attribute_name", "different_qa_variants"}
IDENTITY_KEYS = ("entity_name", "concept_name", "attribute_name")
VARIANTS = {"open_ended_qa", "mcq_variant", "verifiable_qa"}
LETTERS = ("A", "B", "C", "D")
ROLES = ("early-assessment-snapshot", "late-assessment-snapshot")
FILES = ("early.private.json", "late.private.json")
MEDIA = "text/plain; charset=utf-8"
CAP = 1_545_077


class Stop(ValueError):
    """A static, row-free refusal."""


def need(predicate, reason):
    if not predicate:
        raise Stop(reason)


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def encode(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def _fields(pairs):
    result = {}
    for key, value in pairs:
        need(key not in result, "duplicate-json-field")
        result[key] = value
    return result


def parse_json(raw):
    def refuse_constant(_value):
        raise Stop("nonfinite-json-value")
    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=_fields, parse_constant=refuse_constant)
    except (UnicodeError, json.JSONDecodeError, RecursionError):
        raise Stop("invalid-json-wire") from None


def valid_hex(text, size):
    return type(text) is str and re.fullmatch("[0-9a-f]{" + str(size) + "}", text) is not None


@dataclass(frozen=True)
class Source:
    role: str
    cutoff: date
    relative_path: str
    git_blob_sha1: str
    exact_bytes: int
    paper_open_count: int
    etag: str

    @property
    def url(self):
        return f"https://{HOST}/{PROJECT}/{REVISION}/{self.relative_path}"


def source_lock():
    raw = (ROOT / "E488_SOURCE_METADATA.safe.json").read_bytes()
    need(sha256(raw) == SOURCE_LOCK, "source-lock-sha256")
    lock = parse_json(raw)
    need(lock["annotation_exact_host"] == HOST and lock["publisher"] == PROJECT
         and lock["revision"] == REVISION and lock["git_object_hash"] == "sha1"
         and lock["proposed_gets"] == 2 and lock["proposed_combined_body_cap"] == CAP,
         "source-lock-scope")
    need(len(lock["cutoffs"]) == len(ROLES), "source-cutoff-roster")
    result = []
    for row, role in zip(lock["cutoffs"], ROLES):
        cutoff = date.fromisoformat(row["cutoff"])
        need(row["role"] == role
             and row["relative_path"] == f"evolveQA-benchmark/aws/qa_pairs_{cutoff:%B_%d_%Y}.json"
             and row["observed_head_status"] == 200 and row["observed_head_content_type"] == MEDIA
             and row["observed_head_content_length"] == row["exact_bytes"]
             and valid_hex(row["git_blob_sha1"], 40) and valid_hex(row["observed_head_etag_value"], 64),
             "source-object-scope")
        result.append(Source(role, cutoff, row["relative_path"], row["git_blob_sha1"], row["exact_bytes"],
                             row["expected_open_question_records_from_paper"], row["observed_head_etag_value"]))
    need(result[0].cutoff < result[1].cutoff and sum(s.exact_bytes for s in result) == CAP, "source-object-budget")
    return tuple(result)


def locked_stage(pin):
    need(valid_hex(pin, 64), "stage-pin-format")
    manifest = (ROOT / MANIFEST).read_bytes()
    need(sha256(manifest) == pin, "stage-sha256")
    table = {}
    for line in manifest.decode("ascii").splitlines():
        match = re.fullmatch(r"([a-f0-9]{64})  ([A-Za-z0-9_.-]+)", line)
        need(match is not None, "stage-manifest-shape")
        digest, filename = match.groups()
        need(filename not in table, "stage-manifest-repeat")
        table[filename] = digest
    expected = {"PROSPECTIVE_E488.md", "E488_SOURCE_METADATA.safe.json", "capture_e488.py", "census_e488.py",
                "fixture_e488.py", "GENERATED_E488.safe.json", "README.md"}
    need(set(table) == expected, "stage-file-roster")
    for filename, digest in table.items():
        path = ROOT / filename
        need(path.is_file() and not path.is_symlink() and sha256(path.read_bytes()) == digest, "stage-file-binding")
    need(table["PROSPECTIVE_E488.md"] == PROSPECT and table["E488_SOURCE_METADATA.safe.json"] == SOURCE_LOCK,
         "stage-parent-binding")
    return source_lock()


def check_body(raw, source):
    need(len(raw) == source.exact_bytes, "source-exact-length")
    header = f"blob {len(raw)}".encode() + b"\0"
    need(hashlib.sha1(header + raw).hexdigest() == source.git_blob_sha1, "source-exact-git-blob")


def body_receipt(raw, source):
    return {"role": source.role, "cutoff": source.cutoff.isoformat(), "source_bytes": len(raw),
            "source_sha256": sha256(raw), "source_git_blob_sha1": source.git_blob_sha1}


def canonical_new(path):
    need(path.is_absolute() and path.parent == path.parent.resolve() and path.parent.is_dir()
         and not path.exists() and not path.is_symlink(), "fresh-canonical-owner-output")


def write_owner(path, raw):
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as stream:
        stream.write(raw)
    return sha256(raw)


def read_owner(path, cap, exact=False):
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as stream:
        info = os.fstat(stream.fileno())
        need(stat.S_ISREG(info.st_mode) and stat.S_IMODE(info.st_mode) == 0o600 and info.st_uid == os.getuid()
             and info.st_size <= cap and (not exact or info.st_size == cap), "private-input-file-binding")
        value = stream.read(cap + 1)
        need(len(value) == info.st_size, "private-input-file-length")
        return value


def norm(text):
    if type(text) is str:
        folded = unicodedata.normalize("NFC", " ".join(text.split()))
        if folded and all(unicodedata.category(char) not in {"Cc", "Cs"} for char in folded):
            return folded
    return None


def question_id(value):
    if type(value) is str and value and norm(value) == value:
        return value
    if type(value) is int and 0 <= value < 2 ** 63:
        return value
    return None


def strict_date(value):
    if type(value) is str and re.fullmatch(r"[0-9]{2}/[0-9]{2}/[0-9]{4}", value):
        try:
            return datetime.strptime(value, "%m/%d/%Y").date()
        except ValueError:
            pass
    return None


@dataclass(frozen=True)
class Row:
    qid: int | str | None
    identity: tuple
    question: str | None
    answer: str | None
    latest: date | None
    mcq: tuple | None

    def tags(self):
        if self.qid is not None:
            yield ("id", self.qid)
        if self.identity[0] is not None:
            yield ("entity", self.identity[0].casefold())
        if self.question is not None:
            yield ("question", self.question.casefold())


def mapping(value):
    return value if type(value) is dict else {}


def parse_row(value, source, findings):
    counts = findings
    record = mapping(value)
    counts["non_object_rows"] += type(value) is not dict
    counts["rows_with_unregistered_top_level_fields"] += bool(record.keys() - RECORD_KEYS)
    counts["rows_missing_author_top_level_fields"] += bool(RECORD_KEYS - record.keys())
    variants = mapping(record.get("different_qa_variants"))
    counts["rows_with_unregistered_variants"] += bool(variants.keys() - VARIANTS)
    open_qa = mapping(variants.get("open_ended_qa"))
    counts["open_variant_shape_issues"] += bool(open_qa.keys() - {"question", "gold_answer"})
    qid = question_id(record.get("question_id"))
    identity = tuple(norm(record.get(key)) for key in IDENTITY_KEYS)
    stem = norm(open_qa.get("question"))
    answer = norm(open_qa.get("gold_answer"))
    latest = strict_date(record.get("recent_answer_date"))
    counts["missing_or_malformed_id"] += qid is None
    counts["missing_or_malformed_identity"] += None in identity
    counts["missing_or_malformed_open_question"] += stem is None
    counts["missing_or_malformed_open_answer"] += answer is None
    counts["valid_open_records"] += stem is not None and answer is not None
    counts["missing_or_invalid_recent_date"] += latest is None
    counts["recent_dates_after_cutoff"] += latest is not None and latest > source.cutoff

    mcq = mapping(variants.get("mcq_variant"))
    mcq_question = norm(mcq.get("mcq_question"))
    options = mapping(mcq.get("options"))
    choices = tuple(norm(options.get(letter)) for letter in LETTERS)
    label = mcq.get("gold_answer_option")
    good_mcq = (mcq_question is not None and set(options) == set(LETTERS)
                and None not in choices and len(set(choices)) == 4 and label in LETTERS)
    counts["valid_mcq_records"] += good_mcq
    counts["present_unusable_mcq_records"] += "mcq_variant" in variants and not good_mcq
    verifiable = mapping(variants.get("verifiable_qa"))
    yes, no = norm(verifiable.get("yes")), norm(verifiable.get("no"))
    good_verifiable = yes is not None and no is not None and yes != no
    counts["valid_verifiable_records"] += good_verifiable
    counts["present_unusable_verifiable_records"] += "verifiable_qa" in variants and not good_verifiable
    return Row(qid, identity, stem, answer, latest, (mcq_question, choices, label) if good_mcq else None)


def parse_snapshot(raw, source):
    data = parse_json(raw)
    need(type(data) is list, "snapshot-top-level-array")
    findings = Counter()
    rows = [parse_row(value, source, findings) for value in data]
    counts_by_id = Counter(row.qid for row in rows if row.qid is not None)
    counts_by_stem = Counter(row.question for row in rows if row.question is not None)
    findings.update({"author_records": len(rows),
                     "unique_parsed_ids": len(counts_by_id),
                     "duplicate_ids": sum(n > 1 for n in counts_by_id.values()),
                     "duplicate_id_occurrences": sum(n for n in counts_by_id.values() if n > 1),
                     "duplicate_open_stems": sum(n > 1 for n in counts_by_stem.values()),
                     "duplicate_open_stem_occurrences": sum(n for n in counts_by_stem.values() if n > 1)})
    return rows, dict(sorted(findings.items()))


def by_id(rows, start):
    groups = defaultdict(list)
    for ordinal, row in enumerate(rows, start):
        if row.qid is not None:
            groups[row.qid].append(ordinal)
    return groups


def pair_class(a, b, cutoffs):
    if None in a.identity or None in b.identity or a.question is None or b.question is None:
        return "unknown_identity_or_question"
    if a.identity != b.identity or a.question != b.question:
        return "identity_or_question_mismatch"
    if a.answer is None or b.answer is None or a.latest is None or b.latest is None:
        return "unknown_answer_or_date"
    first, last = cutoffs
    if a.latest > first or b.latest > last:
        return "date_after_snapshot"
    if b.latest < a.latest:
        return "regressive_recent_date"
    if a.answer == b.answer:
        return "possible_stable" if a.latest == b.latest else "same_answer_newer_date"
    if first < b.latest <= last:
        return "possible_changed"
    return "distinct_answer_without_cross_cutoff_date"


def candidate_pairs(earlier, later, cutoffs):
    rows = earlier + later
    left = by_id(earlier, 0)
    right = by_id(later, len(earlier))
    result = []
    findings = Counter({"common_parsed_ids": len(left.keys() & right.keys()),
                        "early_only_parsed_ids": len(left.keys() - right.keys()),
                        "late_only_parsed_ids": len(right.keys() - left.keys())})
    for qid in left.keys() & right.keys():
        if len(left[qid]) != 1 or len(right[qid]) != 1:
            findings["ambiguous_id_across_cutoffs"] += 1
            continue
        i, j = left[qid][0], right[qid][0]
        a, b = rows[i], rows[j]
        cls = pair_class(a, b, cutoffs)
        findings[cls] += 1
        if cls in ("possible_changed", "possible_stable"):
            result.append((i, j, cls))
            if a.mcq is not None and b.mcq is not None and a.mcq[:2] == b.mcq[:2]:
                findings[cls + "_same_native_mcq_question_and_ordered_options"] += 1
                if a.mcq[2] != b.mcq[2]:
                    findings[cls + "_same_native_mcq_order_changed_label"] += 1
    for key in ("possible_changed", "possible_stable", "ambiguous_id_across_cutoffs"):
        findings[key] += 0
    return result, dict(sorted(findings.items()))


def union_partition(rows):
    parent = list(range(len(rows)))
    first = {}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, row in enumerate(rows):
        for tag in row.tags():
            previous = first.setdefault(tag, i)
            a, b = find(i), find(previous)
            if a != b:
                parent[max(a, b)] = min(a, b)
    return tuple(find(i) for i in range(len(rows)))


def graph_partition(rows):
    bins = defaultdict(list)
    for i, row in enumerate(rows):
        if row.qid is not None:
            bins[("id", row.qid)].append(i)
        if row.identity[0] is not None:
            bins[("entity", row.identity[0].casefold())].append(i)
        if row.question is not None:
            bins[("question", row.question.casefold())].append(i)
    adjacency = [set() for _ in rows]
    for tag in sorted(bins, key=lambda pair: (pair[0], str(type(pair[1])), pair[1])):
        members = bins[tag]
        for a, b in zip(members, members[1:]):
            adjacency[a].add(b)
            adjacency[b].add(a)
    labels = [-1] * len(rows)
    for start in range(len(rows)):
        if labels[start] == -1:
            stack = [start]
            labels[start] = start
            while stack:
                for neighbor in adjacency[stack.pop()]:
                    if labels[neighbor] == -1:
                        labels[neighbor] = start
                        stack.append(neighbor)
    return tuple(labels)


def assess(early, late, sources, component_floor=200, stratum_floor=60):
    earlier, early_stats = parse_snapshot(early, sources[0])
    later, late_stats = parse_snapshot(late, sources[1])
    arrivals = earlier + later
    graph = union_partition(arrivals)
    need(graph == graph_partition(arrivals), "component-method-disagreement")
    pairs, pair_stats = candidate_pairs(earlier, later, tuple(s.cutoff for s in sources))
    changed, stable = set(), set()
    for i, j, category in pairs:
        need(graph[i] == graph[j], "pair-component-inconsistency")
        (changed if category == "possible_changed" else stable).add(graph[i])
    distinct = changed | stable
    allocated = len(changed) >= stratum_floor and len(stable) >= stratum_floor and len(distinct) >= 2 * stratum_floor
    role_counts = {"early": early_stats, "late": late_stats}
    published_count_matches = all(r["valid_open_records"] == s.paper_open_count
                                 for r, s in zip(role_counts.values(), sources))
    raw_roles_clean = all(counts["non_object_rows"] == 0 for counts in role_counts.values())
    floor_met = len(distinct) >= component_floor and allocated
    return {
        "role_counts": role_counts, "paired_counts": pair_stats,
        "all_row_components": len(set(graph)),
        "independent_partitions_exact": True,
        "eligible_entity_components": len(distinct),
        "possible_changed_entity_components": len(changed),
        "possible_stable_entity_components": len(stable),
        "eligible_both_strata_entity_components": len(changed & stable),
        "possible_changed_fine_eca_groups": len({arrivals[i].identity for i, _, typ in pairs if typ == "possible_changed"}),
        "possible_stable_fine_eca_groups": len({arrivals[i].identity for i, _, typ in pairs if typ == "possible_stable"}),
        "component_floor": component_floor, "each_stratum_floor": stratum_floor,
        "disjoint_stratum_allocation_feasible": allocated,
        "open_counts_match_author_paper": published_count_matches, "all_author_records_objects": raw_roles_clean,
        "passes_capacity_floor": floor_met,
        "qualifies_for_separate_evidence_join_proposal": floor_met and published_count_matches and raw_roles_clean,
        "exact_evidence_qualified": False,
    }


def owner_census(args):
    sources = locked_stage(args.stage_sha256)
    canonical_new(args.output)
    place = args.capture
    need(place.is_absolute() and place == place.resolve() and place.is_dir()
         and stat.S_IMODE(place.stat().st_mode) == 0o700 and place.stat().st_uid == os.getuid(),
         "owner-capture-directory-binding")
    need(set(p.name for p in place.iterdir()) == {*FILES, "transport.safe.json"}, "owner-capture-file-roster")
    receipt_raw = read_owner(place / "transport.safe.json", 16_384)
    need(sha256(receipt_raw) == args.transport_sha256, "capture-receipt-sha256")
    raw = [read_owner(place / path, source.exact_bytes, exact=True)
           for path, source in zip(FILES, sources)]
    for payload, source in zip(raw, sources):
        check_body(payload, source)
    expected = transport_receipt(args.stage_sha256, sources, raw)
    need(parse_json(receipt_raw) == expected, "capture-receipt-binding")
    report = assess(*raw, sources)
    report.update({"study": STUDY, "stage_sha256": args.stage_sha256, "protocol_sha256": PROSPECT,
                   "source_lock_sha256": SOURCE_LOCK, "transport_sha256": args.transport_sha256,
                   "source_receipts": expected["source_receipts"], "annotation_only": True,
                   "raw_archive_or_model_opened": False})
    return write_owner(args.output, encode(report))


def transport_receipt(pin, sources, raw):
    return {"study": STUDY, "protocol_sha256": PROSPECT, "source_lock_sha256": SOURCE_LOCK,
            "stage_sha256": pin, "source_receipts": [body_receipt(payload, source)
                                                   for source, payload in zip(sources, raw)],
            "payload_requests": 2, "redirects_followed": 0, "other_objects_opened": False,
            "transport": "curl-exact-https-identity-and-git-blob"}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--stage-sha256", required=True)
    parser.add_argument("--capture", required=True, type=Path)
    parser.add_argument("--transport-sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    try:
        print(owner_census(parser.parse_args()))
    except Stop as err:
        raise SystemExit(str(err)) from None
    except (OSError, ValueError, TypeError, KeyError):
        raise SystemExit("owner-census-stopped-before-safe-receipt") from None


if __name__ == "__main__":
    main()
