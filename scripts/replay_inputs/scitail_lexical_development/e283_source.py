"""Verify and audit the official SciTail archive, emitting only counts and hashes."""

import argparse
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import io
from itertools import combinations
import json
import os
from pathlib import Path
import re
import stat
import sys
import unicodedata
import zipfile

SHA = "3fccd37350a94ca280b75998568df85fc2fc62843a3198d644fcbf858e6943d5"
ROLES = ("train", "dev", "test")
EXPECTED = {"train": 23596, "dev": 1304, "test": 2126}
PREFIX = "SciTailV1.1"
LABELS = ("entails", "neutral")
WORDS = re.compile(r"[^\W_]+(?:['’][^\W_]+)?")
MIN_TEST = 24
ORIGIN = re.compile(r"(?:SciQ|Pub4|Pub8)(?:Train|Dev|Test)")
LEDGER_HEADER = (
    "Question", "Answer choice", "KB Sentence", "Q+A as Sentence", "Question Source",
    "Num. Support", "Num. Partial", "Num. None", "Total", "IR Position", "Label",
)


class AuditError(Exception):
    pass


def check(condition, code):
    if not condition:
        raise AuditError(code)


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).split()).casefold()


@lru_cache(maxsize=60000)
def words(text):
    tokens = WORDS.findall(text)
    return len(tokens), frozenset(tokens)


def lexical_bucket(left, right):
    denominator = len(left | right)
    return min(4, (5 * len(left & right)) // denominator)


def coarse_length(count):
    return sum(count > boundary for boundary in (7, 11, 15, 23))


@dataclass(frozen=True)
class Row:
    role: str
    premise: str
    hypothesis: str
    label: str
    retrieval: frozenset
    origin: frozenset

    @property
    def questions(self):
        return {question for question, _ in self.retrieval}


def tab_lines(blob, fields):
    for line in blob.splitlines():
        parts = tuple(line.decode("utf-8").split("\t"))
        check(len(parts) == fields, "unexpected_tsv_width")
        yield parts


def read_role_rows(blob):
    file_hashes = {}
    role_summary = {}
    all_rows = []
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        check(archive.testzip() is None, "archive_crc_failed")

        def get(path):
            part = archive.read(f"{PREFIX}/{path}")
            file_hashes[path] = hashlib.sha256(part).hexdigest()
            return part

        canonical = {}
        predictor = {}
        snli = {}
        for role in ROLES:
            canonical[role] = list(tab_lines(get(f"tsv_format/scitail_1.0_{role}.tsv"), 3))
            predictor[role] = list(map(json.loads, get(
                f"predictor_format/scitail_1.0_structure_{role}.jsonl"
            ).splitlines()))
            snli[role] = list(map(json.loads, get(f"snli_format/scitail_1.0_{role}.txt").splitlines()))

        canonical_keys = {key for keys in canonical.values() for key in keys}
        provenance = defaultdict(set)
        ledger_lines = tab_lines(get("all_annotations.tsv"), len(LEDGER_HEADER))
        check(next(ledger_lines) == LEDGER_HEADER, "annotation_ledger_header_changed")
        ledger_count = 0
        for q, a, p, h, origin, _, _, _, _, _, label in ledger_lines:
            ledger_count += 1
            if (p, h, label) not in canonical_keys:
                continue
            check(ORIGIN.fullmatch(origin) is not None, "unexpected_source_category")
            question_answer = normalize(q), normalize(a)
            check(all(question_answer), "original_question_metadata_blank")
            provenance[p, h, label].add((*question_answer, origin))
        check(provenance.keys() == canonical_keys, "incomplete_exact_ledger_coverage")

        for role in ROLES:
            project = lambda r: (r["sentence1"], r["sentence2"], r["gold_label"])
            pred = defaultdict(set)
            for item in predictor[role]:
                pred[project(item)].add((normalize(item["question"]), normalize(item["answer"])))
            raw_counts = Counter(canonical[role])
            pred_counts = Counter(map(project, predictor[role]))
            snli_counts = Counter(
                (p, h, "entails" if label == "entailment" else label)
                for p, h, label in map(project, snli[role])
            )
            check(sum(raw_counts.values()) == EXPECTED[role], "native_role_size_changed")
            check(not pred_counts - raw_counts, "unexpected_predictor_extra_record")
            check(raw_counts == snli_counts, "alternate_snli_multiset_mismatch")
            counts = Counter()
            source_flags = Counter()
            source_categories = Counter()
            labels = Counter()
            for p, h, label in canonical[role]:
                check(label in LABELS, "unexpected_native_label")
                key = p, h, label
                origins = frozenset(origin for _, _, origin in provenance[key])
                ledger_qas = frozenset((q, a) for q, a, _ in provenance[key])
                found_pred = pred.get(key, set())
                check(found_pred <= ledger_qas, "publisher_question_projection_conflict")
                qas = ledger_qas | found_pred
                counts["rows_with_multiple_question_answer_candidates"] += len(qas) > 1
                counts["rows_with_multiple_original_questions"] += len({q for q, _ in qas}) > 1
                counts["rows_with_multiple_origin_categories"] += len(origins) > 1
                counts["rows_with_exact_ledger_join"] += 1
                counts["rows_with_any_predictor_key_match"] += bool(found_pred)
                source_categories.update(origins)
                labels[label] += 1
                row = Row(role, normalize(p), normalize(h), label, qas, origins)
                source_flags[lineage(row.origin)] += 1
                all_rows.append(row)
            role_summary[role] = {
                "canonical_rows": len(canonical[role]),
                "labels": dict(sorted(labels.items())),
                "source_provenance_row_classes": dict(sorted(source_flags.items())),
                "source_category_rows_counting_each_membership": dict(sorted(source_categories.items())),
                "ledger_and_predictor_checks": dict(sorted(counts.items())),
                "predictor_rows": len(predictor[role]),
                "predictor_missing_canonical_row_occurrences": sum((raw_counts - pred_counts).values()),
                "snli_rows_matching_tsv_after_entailment_name_remap": sum(snli_counts.values()),
                "distinct_exact_premise_hypothesis_label_keys": len(raw_counts),
            }
    return all_rows, role_summary, file_hashes, ledger_count


def lineage(origins):
    if not origins:
        return "unresolved"
    has_sciq = any(origin.startswith("SciQ") for origin in origins)
    if has_sciq and any(not origin.startswith("SciQ") for origin in origins):
        return "sciq_and_other"
    return "sciq_only" if has_sciq else "non_sciq_only"


def memberships(rows, full):
    key_to_rows = defaultdict(list)
    row_keys = []
    for index, row in enumerate(rows):
        keys = {row.hypothesis, *row.questions}
        if full:
            keys.add(row.premise)
        keys.discard("")
        row_keys.append(keys)
        for key in keys:
            key_to_rows[key].append(index)
    visited = set()
    scanned_keys = set()
    groups = []
    for index in range(len(rows)):
        if index in visited:
            continue
        fringe = deque([index])
        visited.add(index)
        component = []
        while fringe:
            current = fringe.popleft()
            component.append(current)
            for key in row_keys[current] - scanned_keys:
                scanned_keys.add(key)
                for peer in key_to_rows[key]:
                    if peer in visited:
                        continue
                    visited.add(peer)
                    fringe.append(peer)
        groups.append(component)
    return groups


MODES = ("strict", "coarse_length", "strict_same_original_question_answer", "strict_non_sciq_premises")


def row_bins(records):
    """Measure maximum disjoint pairs inside each prescribed matching stratum."""
    treatments = defaultdict(set)
    metadata = defaultdict(set)
    origins = defaultdict(set)
    raw = Counter()
    for row in records:
        key = row.premise, row.hypothesis
        treatments[key].add(row.label)
        metadata[key].update(row.retrieval)
        origins[key].update(row.origin)
        raw[(*key, row.label)] += 1
    bin_counts = {mode: defaultdict(Counter) for mode in MODES}
    stats = Counter()
    for key, labels in treatments.items():
        p, h = key
        if len(labels) != 1:
            stats["conflicting_premise_hypothesis_keys"] += 1
            stats["rows_in_conflicting_premise_hypothesis_keys"] += sum(raw[(*key, label)] for label in labels)
            continue
        label = next(iter(labels))
        stats["same_label_repeat_occurrences"] += raw[(*key, label)] - 1
        if p == h:
            stats["keys_with_identical_premise_and_hypothesis"] += 1
            continue
        length, p_set = words(p)
        _, h_set = words(h)
        if not p_set or not h_set:
            stats["keys_with_empty_premise_or_hypothesis_word_set"] += 1
            continue
        bucket = lexical_bucket(p_set, h_set)
        bin_counts["strict"][h, length, bucket][label] += 1
        bin_counts["coarse_length"][h, coarse_length(length), bucket][label] += 1
        if len(metadata[key]) == 1:
            question_answer = next(iter(metadata[key]))
            bin_counts["strict_same_original_question_answer"][h, length, bucket, question_answer][label] += 1
        if lineage(origins[key]) == "non_sciq_only":
            bin_counts["strict_non_sciq_premises"][h, length, bucket][label] += 1
    return bin_counts, stats


def summarize_bins(bins):
    result = {}
    for mode, mode_bins in bins.items():
        by_hypothesis = Counter()
        for (hypothesis, *_), label_counts in mode_bins.items():
            pairs = min(label_counts[label] for label in LABELS)
            if pairs:
                by_hypothesis[hypothesis] += pairs
        result[mode] = by_hypothesis
    return result


def partition_summary(rows, grouped, candidates_by_role):
    by_pattern = defaultdict(lambda: {
        "components": 0, "rows_by_role": dict.fromkeys(ROLES, 0),
        "components_with_strict_pairs_by_role": dict.fromkeys(ROLES, 0),
        "pairable_strict_hypotheses_by_role": dict.fromkeys(ROLES, 0),
        "strict_pairs_by_role": dict.fromkeys(ROLES, 0),
        "strict_same_retrieval_components_by_role": dict.fromkeys(ROLES, 0),
        "strict_same_retrieval_pairs_by_role": dict.fromkeys(ROLES, 0),
        "strict_non_sciq_pairs_in_clean_components_by_role": dict.fromkeys(ROLES, 0),
        "strict_non_sciq_clean_components_by_role": dict.fromkeys(ROLES, 0),
    })
    for group in grouped:
        hypotheses = defaultdict(set)
        role_counts = Counter()
        clean = all(lineage(rows[index].origin) == "non_sciq_only" for index in group)
        for index in group:
            row = rows[index]
            hypotheses[row.role].add(row.hypothesis)
            role_counts[row.role] += 1
        which = "+".join(role for role in ROLES if role in role_counts)
        summary = by_pattern[which]
        summary["components"] += 1
        for role, scoped in hypotheses.items():
            candidates = candidates_by_role[role]
            strict = candidates["strict"]
            strict_hypotheses = scoped & strict.keys()
            summary["rows_by_role"][role] += role_counts[role]
            summary["components_with_strict_pairs_by_role"][role] += bool(strict_hypotheses)
            summary["pairable_strict_hypotheses_by_role"][role] += len(strict_hypotheses)
            summary["strict_pairs_by_role"][role] += sum(strict[h] for h in strict_hypotheses)
            same = candidates["strict_same_original_question_answer"]
            same_count = sum(same[h] for h in scoped)
            summary["strict_same_retrieval_components_by_role"][role] += bool(same_count)
            summary["strict_same_retrieval_pairs_by_role"][role] += same_count
            if clean:
                non_sciq = candidates["strict_non_sciq_premises"]
                non_sciq_count = sum(non_sciq[h] for h in scoped)
                summary["strict_non_sciq_clean_components_by_role"][role] += bool(non_sciq_count)
                summary["strict_non_sciq_pairs_in_clean_components_by_role"][role] += non_sciq_count
    return {
        "components": len(grouped),
        "largest_component_rows": max(map(len, grouped), default=0),
        "components_by_role_pattern": dict(sorted(by_pattern.items())),
        "cross_role_rows_by_role": {
            role: sum(details["rows_by_role"][role] for key, details in by_pattern.items() if "+" in key)
            for role in ROLES
        },
    }


def direct_overlap(rows):
    by_role = {
        role: {
            "premise": {row.premise for row in rows if row.role == role} - {""},
            "hypothesis": {row.hypothesis for row in rows if row.role == role} - {""},
            "question": set().union(*(row.questions for row in rows if row.role == role)) - {""},
        }
        for role in ROLES
    }
    counts = {role: {field: len(keys) for field, keys in values.items()} for role, values in by_role.items()}
    pairs = {}
    for first, second in combinations(ROLES, 2):
        pairs[f"{first}+{second}"] = {
            f"{f}+{s}": len(first_set & second_set)
            for f, first_set in by_role[first].items() for s, second_set in by_role[second].items()
        }
    return {"distinct_values_by_role_and_field": counts, "field_intersections_by_role_pair": pairs}


def source_audit(path):
    status = path.stat()
    check(stat.S_ISREG(status.st_mode) and status.st_uid == os.getuid()
          and stat.S_IMODE(status.st_mode) == 0o600, "source_archive_must_be_owner_only")
    blob = path.read_bytes()
    check(hashlib.sha256(blob).hexdigest() == SHA, "publisher_archive_sha256_mismatch")
    rows, role_summaries, role_member_hashes, ledger_count = read_role_rows(blob)
    role_candidates = {}
    for role in ROLES:
        bins, duplicate_stats = row_bins(row for row in rows if row.role == role)
        by_hypothesis = summarize_bins(bins)
        role_candidates[role] = by_hypothesis
        role_summaries[role]["candidate_eligibility_exclusions"] = {
            key: duplicate_stats[key] for key in (
                "conflicting_premise_hypothesis_keys", "rows_in_conflicting_premise_hypothesis_keys",
                "same_label_repeat_occurrences", "keys_with_identical_premise_and_hypothesis",
                "keys_with_empty_premise_or_hypothesis_word_set",
            )
        }
        role_summaries[role]["matched_candidates"] = {
            mode: {
                "pairable_hypotheses": len(values),
                "maximum_disjoint_pairs": sum(values.values()),
                "largest_pair_count_for_one_hypothesis": max(values.values(), default=0),
            }
            for mode, values in by_hypothesis.items()
        }
    joined = {
        name: partition_summary(rows, memberships(rows, full), role_candidates)
        for name, full in (("question_and_hypothesis", False), ("full_question_hypothesis_premise", True))
    }
    test_only = joined["full_question_hypothesis_premise"]["components_by_role_pattern"].get("test", {})
    held = test_only.get("components_with_strict_pairs_by_role", {}).get("test", 0)
    return {
        "schema": "scitail_e283_source_pair_capacity_v1",
        "source": {
            "official_version": "SciTailV1.1",
            "archive_sha256": SHA,
            "archive_bytes": len(blob),
            "official_role_and_ledger_file_sha256": dict(sorted(role_member_hashes.items())),
            "ledger_rows": ledger_count,
            "original_question_field": "explicitly documented question",
            "unique_source_question_id": "not_present_in_enumerated_native_schema",
        },
        "roles": role_summaries,
        "exact_family_overlap": {"direct": direct_overlap(rows), "components": joined},
        "held_capacity": {
            "observed_qualifying_test_only_components": held,
            "required_qualifying_test_only_components": MIN_TEST,
            "numeric_source_decision": "go_source_capacity_only" if held >= MIN_TEST else "stop_independent_capacity",
            "cross_source_openbookqa_sciq": "exact_prior_private_projections_unavailable",
            "publisher_sciq_overlap_status": "release_has_sciq_origin_flag",
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        aggregate = source_audit(args.archive)
        with os.fdopen(os.open(args.output, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600),
                       "w", encoding="utf-8") as destination:
            json.dump(aggregate, destination, indent=2, sort_keys=True)
            destination.write("\n")
    except AuditError as failure:
        sys.exit(f"Audit stopped with code {failure}")
    except (OSError, TypeError, ValueError, KeyError, StopIteration, zipfile.BadZipFile):
        sys.exit("Audit stopped with code malformed_input_or_io")


if __name__ == "__main__":
    main()
