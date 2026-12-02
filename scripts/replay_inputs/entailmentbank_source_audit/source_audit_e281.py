#!/usr/bin/env python3
"""Read the pinned publisher archive privately and emit aggregate statistics only."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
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

SHA256 = "fe05a02f181bb3d27fa2f8bafda824f7a988af9df59f848d694458925be7c497"
PREFIX = "entailment_trees_emnlp2021_data_v3/dataset"
ROLES = ("train", "dev", "test")
TASKS = (1, 2, 3)
EXPECTED_ROWS = dict(zip(ROLES, (1313, 187, 340)))
MIN_HELD = 24
PREMISE = r"(?:sent|int)\d+"
STEP = re.compile(
    rf"(?:^|(?<=;))\s*({PREMISE}(?:\s*&\s*{PREMISE})*)"
    r"\s*->\s*(hypothesis|int\d+)\b"
)
SENT_ID = re.compile(r"sent\d+")
CONTEXT_ITEM = re.compile(r"(?<!\S)(sent\d+):\s*")


class AuditError(Exception):
    """A public error code with no native row content."""


def require(condition, code):
    if not condition:
        raise AuditError(code)


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).split()).casefold()


@dataclass
class Graph:
    issues: set
    leaves: frozenset
    depth: int
    steps: int
    fanin: tuple
    reused: int


def parse_proof(text, triple_ids):
    text = text.strip()
    if not text:
        return Graph({"proof_unavailable"}, frozenset(), 0, 0, (), 0)
    headers = list(STEP.finditer(text))
    issues = set()
    if not headers or text[:headers[0].start()].strip():
        return Graph({"invalid_step_format"}, frozenset(), 0, 0, (), 0)
    clauses = {}
    references = Counter()
    signatures = set()
    fanin = []
    for index, match in enumerate(headers):
        end = headers[index + 1].start() if index + 1 < len(headers) else len(text)
        suffix = text[match.end():end].strip().rstrip(";").strip()
        premises = tuple(token.strip() for token in match[1].split("&"))
        target = match[2]
        if (target == "hypothesis" and suffix) or (
            target != "hypothesis" and (not suffix.startswith(":") or not suffix[1:].strip())
        ):
            issues.add("invalid_step_format")
        signature = target, tuple(sorted(premises))
        if signature in signatures:
            issues.add("duplicate_clause")
        signatures.add(signature)
        if target in clauses:
            issues.add("duplicate_conclusion")
        clauses[target] = premises
        if len(set(premises)) != len(premises):
            issues.add("duplicate_premise")
        fanin.append(len(set(premises)))
        references.update(premise for premise in premises if premise.startswith("int"))
    if "hypothesis" not in clauses:
        issues.add("missing_hypothesis_root")

    depths = {}
    visited_from_root = set()
    leaves = set()

    def visit(node, active, rooted):
        if rooted:
            visited_from_root.add(node)
        if node.startswith("sent"):
            if node not in triple_ids:
                issues.add("missing_leaf")
            if rooted:
                leaves.add(node)
            return 0
        if node not in clauses:
            issues.add("missing_intermediate")
            return 0
        if node in active:
            issues.add("cycle")
            return 0
        if node not in depths:
            depths[node] = 1 + max(
                visit(premise, active | {node}, rooted) for premise in clauses[node]
            )
        return depths[node]

    depth = visit("hypothesis", set(), True) if "hypothesis" in clauses else 0
    for target in clauses.keys() - visited_from_root:
        issues.add("orphan_inference")
        visit(target, set(), False)
    return Graph(
        issues,
        frozenset(leaves),
        depth,
        len(headers),
        tuple(fanin),
        sum(count > 1 for count in references.values()),
    )


@dataclass(frozen=True)
class SourceRecord:
    role: str
    release_id: str
    question: str
    hypothesis: str
    gold: frozenset
    context: frozenset
    candidate: bool
    wider: bool


def histogram(counts):
    return {str(key): value for key, value in sorted(counts.items())}


def read_member(raw, role):
    counts = Counter()
    issue_counts = Counter()
    steps = Counter()
    graph_depths = Counter()
    leaf_ids = Counter()
    leaf_texts = Counter()
    fanins = Counter()
    intermediate_reuse = Counter()
    qualified_distractors = Counter()
    rows = []
    for line in raw.splitlines():
        try:
            item = json.loads(line)
        except (ValueError, UnicodeError):
            raise AuditError("invalid_jsonl") from None
        identifier, question, hypothesis = (
            item.get("id"), item.get("question"), item.get("hypothesis")
        )
        require(all(isinstance(value, str) and normalize(value) for value in (
            identifier, question, hypothesis
        )), "invalid_identity_fields")
        meta = item.get("meta")
        require(isinstance(meta, dict), "invalid_metadata")
        triples = meta.get("triples")
        require(isinstance(triples, dict) and triples and all(
            SENT_ID.fullmatch(key) and isinstance(value, str) and normalize(value)
            for key, value in triples.items()
        ), "invalid_triples_schema")
        context = item.get("context")
        require(isinstance(context, str), "invalid_context_type")
        context_parts = CONTEXT_ITEM.split(context)
        published_ids = context_parts[1::2]
        displayed = dict(zip(published_ids, (part.strip() for part in context_parts[2::2])))
        require(not context_parts[0].strip() and len(published_ids) == len(displayed)
                and displayed == triples, "context_metadata_disagree")
        resolved = {key: normalize(value) for key, value in triples.items()}
        proof = item.get("proof")
        require(isinstance(proof, str), "invalid_proof_type")
        graph = parse_proof(proof, triples.keys())
        counts["rows"] += 1
        counts["blank_proof_rows"] += not proof.strip()
        counts["valid_rooted_proof_rows"] += not graph.issues
        issue_counts.update(graph.issues)

        distractor_ids = meta.get("distractors", [])
        require(isinstance(distractor_ids, list) and all(
            isinstance(key, str) and key in triples for key in distractor_ids
        ), "invalid_explicit_distractors")
        counts["rows_with_explicit_publisher_distractors"] += bool(distractor_ids)
        counts["rows_with_duplicate_distractor_ids"] += len(set(distractor_ids)) != len(distractor_ids)
        # An orphan clause or a repeated premise does not change the set of
        # text leaves reachable from the hypothesis. Preserve those identities
        # for overlap even when the row fails strict structural qualification.
        gold = frozenset(
            resolved[leaf] for leaf in graph.leaves
        ) if graph.issues <= {"orphan_inference", "duplicate_premise"} else frozenset()
        counts["rows_with_complete_used_gold_leaf_set_for_overlap"] += bool(gold)
        candidate = False
        wider = False
        if not graph.issues:
            step_declared = item.get("length_of_proof")
            depth_declared = item.get("depth_of_proof")
            counts["step_count_declared"] += isinstance(step_declared, int)
            counts["depth_declared"] += isinstance(depth_declared, int)
            counts["step_count_mismatch"] += isinstance(step_declared, int) and step_declared != graph.steps
            counts["depth_mismatch"] += isinstance(depth_declared, int) and depth_declared != graph.depth
            steps[graph.steps] += 1
            graph_depths[graph.depth] += 1
            leaf_ids[len(graph.leaves)] += 1
            fanins.update(graph.fanin)
            intermediate_reuse[graph.reused] += 1
            counts["rows_with_gold_distractor_id_overlap"] += bool(set(distractor_ids) & graph.leaves)
            counts["rows_with_unclassified_presented_sentence_ids"] += bool(
                set(triples) - set(distractor_ids) - graph.leaves
            )
            leaf_texts[len(gold)] += 1
            available_distractors = {resolved[key] for key in distractor_ids} - gold
            qualified_distractors[len(available_distractors)] += 1
            exact_two = len(graph.leaves) == len(gold) == 2
            strict_two = exact_two and graph.steps == 1 and graph.fanin == (2,)
            counts["strict_two_premise_structural_deletion_rows"] += strict_two
            wider = exact_two and graph.steps > 1
            counts["wider_two_leaf_multistep_rows"] += wider
            counts["wider_two_leaf_multistep_with_two_distinct_distractors_rows"] += wider and len(available_distractors) >= 2
            candidate = strict_two and len(available_distractors) >= 2
            counts["strict_two_premise_with_two_distinct_distractors_rows"] += candidate

        rows.append(SourceRecord(
            role, identifier, normalize(question), normalize(hypothesis), gold,
            frozenset(resolved.values()), candidate, wider
        ))
    id_counts = Counter(row.release_id for row in rows)
    counts["distinct_release_ids"] = len(id_counts)
    counts["rows_in_repeated_release_id_groups"] = sum(
        frequency for frequency in id_counts.values() if frequency > 1
    )
    return rows, {
        "counts": dict(sorted(counts.items())),
        "proof_issue_counts": dict(sorted(issue_counts.items())),
        "inference_step_count_by_valid_proof": histogram(steps),
        "inference_depth_by_valid_proof": histogram(graph_depths),
        "leaf_id_count_by_valid_proof": histogram(leaf_ids),
        "distinct_normalized_leaf_text_count_by_valid_proof": histogram(leaf_texts),
        "distinct_premise_fan_in_by_valid_inference": histogram(fanins),
        "reused_intermediate_count_by_valid_proof": histogram(intermediate_reuse),
        "distinct_nongold_publisher_distractor_count_by_valid_proof": histogram(qualified_distractors),
    }


def identity_keys(row, partition):
    yield "release_id", row.release_id
    yield "question", row.question
    yield "hypothesis", row.hypothesis
    if row.gold:
        yield "complete_gold_leaf_set", row.gold
    if partition >= 2:
        evidence = row.gold if partition == 2 else row.context
        for sentence in evidence:
            yield "evidence_sentence", sentence


def components(rows, partition):
    parents = list(range(len(rows)))
    sizes = [1] * len(rows)

    def find(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(i, j):
        i, j = find(i), find(j)
        if i == j:
            return
        if sizes[i] < sizes[j]:
            i, j = j, i
        parents[j] = i
        sizes[i] += sizes[j]

    first = {}
    for index, row in enumerate(rows):
        for key in identity_keys(row, partition):
            union(index, first.setdefault(key, index))
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        groups[find(index)].append(row)
    return groups.values()


def overlap_summary(rows, partition):
    channels = {
        "release_id": lambda row: {row.release_id},
        "question": lambda row: {row.question},
        "hypothesis": lambda row: {row.hypothesis},
        "complete_gold_leaf_set": lambda row: {row.gold} if row.gold else set(),
        "any_gold_leaf_sentence": lambda row: row.gold,
        "any_presented_context_sentence": lambda row: row.context,
    }
    direct = {}
    for channel, keys in channels.items():
        by_role = {role: defaultdict(int) for role in ROLES}
        for row in rows:
            for key in keys(row):
                by_role[row.role][key] += 1
        direct[channel] = {
            "distinct_by_role": {role: len(by_role[role]) for role in ROLES},
            "keys_occurring_in_multiple_rows_by_role": {
                role: sum(count > 1 for count in by_role[role].values()) for role in ROLES
            },
            "pair_intersection_distinct": {
                f"{first}+{second}": len(by_role[first].keys() & by_role[second].keys())
                for first, second in combinations(ROLES, 2)
            },
            "triple_intersection_distinct": len(set.intersection(
                *(set(role_dict) for role_dict in by_role.values())
            )),
        }

    roles_grouped = defaultdict(lambda: {
        "components": 0, "rows": dict.fromkeys(ROLES, 0),
        "eligible_components": 0, "eligible_rows": dict.fromkeys(ROLES, 0),
    })
    group_list = list(components(rows, partition))
    for group in group_list:
        role_pattern = "+".join(role for role in ROLES if any(row.role == role for row in group))
        stats = roles_grouped[role_pattern]
        stats["components"] += 1
        stats["eligible_components"] += any(row.candidate for row in group)
        for row in group:
            stats["rows"][row.role] += 1
            stats["eligible_rows"][row.role] += row.candidate
    test_only = roles_grouped["test"]
    return {
        "components": len(group_list),
        "largest_component_rows": max(map(len, group_list), default=0),
        "components_by_role_pattern": {
            key: value for key, value in sorted(roles_grouped.items()) if value["components"]
        },
        "rows_in_cross_role_components": {
            role: sum(stats["rows"][role] for pattern, stats in roles_grouped.items() if "+" in pattern)
            for role in ROLES
        },
        "eligible_rows_in_cross_role_components": {
            role: sum(stats["eligible_rows"][role] for pattern, stats in roles_grouped.items() if "+" in pattern)
            for role in ROLES
        },
        "test_exclusive_components": test_only["components"],
        "test_exclusive_rows": test_only["rows"]["test"],
        "eligible_test_exclusive_components": test_only["eligible_components"],
        "eligible_test_exclusive_rows": test_only["eligible_rows"]["test"],
    }, direct


def audit(path):
    archive_stat = path.stat()
    require(stat.S_ISREG(archive_stat.st_mode) and archive_stat.st_uid == os.getuid()
            and stat.S_IMODE(archive_stat.st_mode) == 0o600, "archive_must_be_owner_only")
    blob = path.read_bytes()
    digest = hashlib.sha256(blob).hexdigest()
    require(digest == SHA256, "wrong_publisher_archive_sha256")
    summaries = {}
    member_hashes = {}
    records = {}
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        require(archive.testzip() is None, "archive_crc_failed")
        for task in TASKS:
            summaries[str(task)] = {}
            records[task] = {}
            for role in ROLES:
                member = f"{PREFIX}/task_{task}/{role}.jsonl"
                native = archive.read(member)
                member_hashes[f"task_{task}/{role}.jsonl"] = hashlib.sha256(native).hexdigest()
                rows, stats = read_member(native, role)
                require(len(rows) == EXPECTED_ROWS[role], "role_member_size_changed")
                records[task][role] = rows
                summaries[str(task)][role] = stats

    same_role_agreement = {}
    for task in (2, 3):
        result = {}
        for role in ROLES:
            first = records[1][role]
            second = records[task][role]

            def matched(project, keep=lambda row: True):
                left = Counter(project(row) for row in first if keep(row))
                right = Counter(project(row) for row in second if keep(row))
                return sum((left & right).values())

            result[role] = {
                "matched_id_rows_with_multiplicity": matched(lambda row: row.release_id),
                "matched_id_question_hypothesis_rows_with_multiplicity": matched(
                    lambda row: (row.release_id, row.question, row.hypothesis)
                ),
                "matched_id_nonempty_complete_gold_leaf_set_rows_with_multiplicity": matched(
                    lambda row: (row.release_id, row.gold), lambda row: bool(row.gold)
                ),
            }
        same_role_agreement[f"task_1_and_task_{task}"] = result

    task2 = [row for role in ROLES for row in records[2][role]]
    require(all(row.gold for row in task2), "task2_gold_coverage_incomplete")
    partitions = {}
    partitions["p1_identity_and_complete_gold"], direct = overlap_summary(task2, 1)
    partitions["p2_add_any_gold_leaf"], _ = overlap_summary(task2, 2)
    partitions["p3_add_any_presented_context"], _ = overlap_summary(task2, 3)
    eligible = partitions["p3_add_any_presented_context"]["eligible_test_exclusive_components"]
    return {
        "schema": "entailmentbank_source_audit_e281_v1",
        "source": {
            "release": "v3_May6_2022",
            "archive_file": "entailment_trees_emnlp2021_data_v3.zip",
            "archive_bytes": len(blob),
            "archive_sha256": digest,
            "archive_md5": hashlib.md5(blob).hexdigest(),
            "role_member_sha256": dict(sorted(member_hashes.items())),
        },
        "native_topology_by_task_and_role": summaries,
        "same_role_tasks_id_checks_no_pooling": same_role_agreement,
        "task2_exact_overlap": {"direct": direct, "partitions": partitions},
        "task2_independent_held_capacity": {
            "prespecified_required_qualifying_test_exclusive_components": MIN_HELD,
            "observed_qualifying_test_exclusive_components": eligible,
            "decision": "go_source_capacity_only" if eligible >= MIN_HELD else "stop_insufficient_source_components",
            "semantic_deletion_or_counterfactual": "no_publisher_labels_or_separate_audit",
            "cross_source_openbookqa_sciq": "unassessed_exact_prior_projections_unavailable",
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        summary = audit(args.archive)
        with os.fdopen(os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600),
                       "w", encoding="utf-8") as out:
            json.dump(summary, out, indent=2, sort_keys=True)
            out.write("\n")
    except AuditError as error:
        sys.exit(f"Audit stopped with code {error}")
    except (OSError, ValueError, TypeError, KeyError, RecursionError, zipfile.BadZipFile):
        sys.exit("Audit stopped with code malformed_input_or_io")


if __name__ == "__main__":
    main()
