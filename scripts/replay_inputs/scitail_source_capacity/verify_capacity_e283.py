"""Independent exact full-family and matched-pair verification."""

from collections import defaultdict
import hashlib
import itertools
import json
from pathlib import Path
import re
import sys
import unicodedata
import zipfile

ROLES = ("train", "dev", "test")


def exact_normal(text):
    return " ".join(unicodedata.normalize("NFKC", text).split()).casefold()


def parse_tab(archive, path):
    with archive.open("SciTailV1.1/" + path) as handle:
        for line in handle:
            yield line.decode().rstrip("\r\n").split("\t")


def extract(archive):
    canonical = []
    for role in ROLES:
        for p, h, label in parse_tab(archive, f"tsv_format/scitail_1.0_{role}.tsv"):
            canonical.append((role, (p, h, label)))
    wanted = {key for _, key in canonical}
    questions = defaultdict(set)
    origins = defaultdict(set)
    for (q, a, p, h, source, *_votes, label) in parse_tab(archive, "all_annotations.tsv"):
        key = (p, h, label)
        if key in wanted:
            questions[key].add(exact_normal(q))
            origins[key].add(source)
    assert len(questions) == len(wanted)
    return canonical, questions, origins


def group_indices(canonical, questions):
    parent = list(range(len(canonical)))

    def find(i):
        cursor = i
        while parent[cursor] != cursor:
            cursor = parent[cursor]
        while parent[i] != cursor:
            i, parent[i] = parent[i], cursor
        return cursor

    prior = {}
    for i, (_, key) in enumerate(canonical):
        p, h, _ = key
        for k in {exact_normal(p), exact_normal(h)} | questions[key]:
            if k:
                parent[find(i)] = find(prior.setdefault(k, i))
    return [find(i) for i in range(len(canonical))]


def neighborhood(left, right, h):
    get = lambda s: re.findall(r"[^\W_]+(?:['’][^\W_]+)?", s)
    left_words, right_words, h_set = get(left), get(right), set(get(h))
    if len(left_words) != len(right_words) or not len(left_words) or not h_set:
        return False

    def bucket(tokens):
        as_set = set(tokens)
        fraction = len(as_set & h_set) / len(as_set | h_set)
        return sum(fraction >= threshold for threshold in (0.2, 0.4, 0.6, 0.8))

    return bucket(left_words) == bucket(right_words)


def maximum_matching(treatments, hypothesis):
    positive = [p for p, labels in treatments.items() if labels == {"entails"} and p != hypothesis]
    negative = [p for p, labels in treatments.items() if labels == {"neutral"} and p != hypothesis]
    adj = {
        positive_p: [negative_p for negative_p in negative if neighborhood(positive_p, negative_p, hypothesis)]
        for positive_p in positive
    }
    links = {}

    def augment(left, seen):
        for right in adj[left]:
            if right not in seen:
                seen.add(right)
                if right not in links or augment(links[right], seen):
                    links[right] = left
                    return True
        return False

    for candidate in positive:
        augment(candidate, set())
    return len(links)


def verify(archive_path, result_path):
    blob = archive_path.read_bytes()
    assert hashlib.sha256(blob).hexdigest() == (
        "3fccd37350a94ca280b75998568df85fc2fc62843a3198d644fcbf858e6943d5"
    )
    with zipfile.ZipFile(archive_path) as archive:
        canonical, questions, origins = extract(archive)
    root = group_indices(canonical, questions)
    group_roles = defaultdict(set)
    group_size = defaultdict(int)
    group_sciq = defaultdict(bool)
    for i, (role, key) in enumerate(canonical):
        family = root[i]
        group_roles[family].add(role)
        group_size[family] += 1
        group_sciq[family] |= any(origin.startswith("SciQ") for origin in origins[key])

    result = json.loads(result_path.read_text())
    primary = result["exact_family_overlap"]["components"]["full_question_hypothesis_premise"]
    assert len(group_roles) == primary["components"] == 1478
    assert len(canonical) == 27026
    assert max(group_size.values()) == primary["largest_component_rows"] == 193
    wanted = ((350, 522, 33, 54, 602), (10, 13, 6, 8, 22), (25, 31, 10, 12, 43))
    for role, reference in zip(ROLES, wanted):
        eligible = defaultdict(lambda: defaultdict(set))
        owners = {}
        for i, (declared, (raw_premise, raw_hypothesis, label)) in enumerate(canonical):
            if declared == role:
                hypothesis = exact_normal(raw_hypothesis)
                eligible[hypothesis][exact_normal(raw_premise)].add(label)
                owners.setdefault(hypothesis, root[i])
                assert owners[hypothesis] == root[i]

        pairs = defaultdict(int)
        for hypothesis, choices in eligible.items():
            match_count = maximum_matching(choices, hypothesis)
            if match_count:
                pairs[owners[hypothesis]] += match_count
        pure = {family for family in pairs if group_roles[family] == {role}}
        non_sciq = {family for family in pure if not group_sciq[family]}
        measured = (
            len(pure), sum(pairs[i] for i in pure),
            len(non_sciq), sum(pairs[i] for i in non_sciq), sum(pairs.values())
        )
        by_mode = primary["components_by_role_pattern"][role]
        assert measured == reference == (
            by_mode["components_with_strict_pairs_by_role"][role],
            by_mode["strict_pairs_by_role"][role],
            by_mode["strict_non_sciq_clean_components_by_role"][role],
            by_mode["strict_non_sciq_pairs_in_clean_components_by_role"][role],
            result["roles"][role]["matched_candidates"]["strict"]["maximum_disjoint_pairs"],
        )
        print(f"{role} strict_components={measured[0]} strict_pairs={measured[1]} "
              f"non_sciq_components={measured[2]} non_sciq_pairs={measured[3]}")
    assert result["held_capacity"]["numeric_source_decision"] == "go_source_capacity_only"


if __name__ == "__main__":
    try:
        verify(Path(sys.argv[1]), Path(sys.argv[2]))
    except (AssertionError, OSError, ValueError, KeyError, TypeError, IndexError):
        sys.exit("Independent SciTail verification stopped")
