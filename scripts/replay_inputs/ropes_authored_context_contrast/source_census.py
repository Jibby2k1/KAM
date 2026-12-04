"""Run the frozen author-contrast source census without exporting row material."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha1, sha256
from io import BytesIO
from itertools import product
import json
import os
from pathlib import Path
import sys
import tarfile
import unicodedata


HERE = Path(__file__).resolve().parent
E311 = HERE.parent / "ropes_context_swap_source"
sys.path.insert(0, str(E311))
import audit_e311 as previous


PROTOCOL = "b372ff5a3ec9e6016bb1f0fa1c323c616cbd9ba10c757c6273b4f649cacbca1f"
UPSTREAM = "e2b87316ba7b30093bc9ffbc340e6550cab79f67"
PRIOR_RECEIPT = "8f4167fc5420c5ce3ba2f5bebf43314c966845859e35d7308a41ab9a47d4ac1c"
PUBLISHER_MEMBERS = {
    "original": ("ropes/data/ropes_contrast_set_original_032820.json", 1_117_280,
                 "e355aad52252cb45339bb39ccde36774c5b4abcb"),
    "edit": ("ropes/data/ropes_contrast_set_032820.json", 1_139_319,
             "aab3147f173bb0e53cc6d59c04c8b3071ccbd40c"),
}
COMPARATORS = {"sciq": previous.previous_sciq, "openbook": previous.previous_openbook, "eqasc": previous.previous_eqasc}
CONTEXT_IDS = ("context_id", "paragraph_id", "para_id", "source_id")
FIELDS = ("background", "situation", "question")
LANES = ("situation", "background")
SALT = b"kam-ropes-authored-contrast-v1"


class SourceError(ValueError):
    """A source-safe failure with no text, identifier, or annotation from a row."""


def require(condition, description):
    if not condition:
        raise SourceError(description)


def digest(data):
    return sha256(data).hexdigest()


def wire(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def literal(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


@dataclass(frozen=True)
class Row:
    role: str
    id: str
    question: str
    background: str
    situation: str
    source_ids: tuple = ()


def authenticated_member(path, kind):
    _, size, git_blob = PUBLISHER_MEMBERS[kind]
    require(path.stat().st_size == size, "Publisher Git blob has the wrong byte length")
    raw = path.read_bytes()
    framing = f"blob {len(raw)}\0".encode()
    require(len(raw) == size and sha1(framing + raw).hexdigest() == git_blob,
            "Publisher Git blob is outside the frozen pin")
    return raw


def nonempty_text(value):
    return isinstance(value, str) and bool(value.strip())


def projected_rows(raw, role):
    payload, omitted = previous.projected_json(raw, {b'"answers"'})
    require(set(payload) == {"data", "version"} and isinstance(payload["data"], list) and payload["data"],
            "Publisher document envelope changed")
    shape, rows = [], []
    for article in payload["data"]:
        require(set(article) == {"title", "paragraphs"} and isinstance(article["paragraphs"], list),
                "Publisher article envelope changed")
        paragraphs = []
        for para in article["paragraphs"]:
            require(set(para) - set(CONTEXT_IDS) == {"background", "situation", "qas"} and
                    all(nonempty_text(para[key]) for key in ("background", "situation")) and
                    isinstance(para["qas"], list), "Publisher context schema changed")
            source_ids = tuple((key, str(para[key])) for key in CONTEXT_IDS if key in para and para[key] is not None)
            for qa in para["qas"]:
                require(set(qa) == {"id", "question", "answers"} and nonempty_text(qa["id"]) and
                        nonempty_text(qa["question"]) and qa["answers"] == [], "Publisher QA projection changed")
                rows.append(Row(role, qa["id"], qa["question"], para["background"], para["situation"], source_ids))
            paragraphs.append(len(para["qas"]))
        shape.append(tuple(paragraphs))
    require(len(rows) == len({row.id for row in rows}) == omitted, "Publisher QA identity or projection count changed")
    return tuple(shape), rows


def owner_labels(raw, rows):
    labels = {}
    for article in json.loads(raw)["data"]:
        for para in article["paragraphs"]:
            for qa in para["qas"]:
                answers = qa["answers"]
                require(isinstance(answers, list) and
                        all(isinstance(item, dict) and isinstance(item.get("text"), str) for item in answers),
                        "Publisher answers have an unexpected annotation shape")
                labels[qa["id"]] = tuple(item["text"] for item in answers)
    require(tuple(labels) == tuple(row.id for row in rows), "Owner answer order failed source replay")
    return labels


def edit_pattern(original, edit):
    return "+".join(field for field in FIELDS if literal(getattr(original, field)) != literal(getattr(edit, field))) or "none"


def correspondence(original_rows, pairs, lane):
    fixed = next(field for field in LANES if field != lane)
    signature = lambda row: (literal(row.question), literal(getattr(row, fixed)))
    signatures = Counter(map(signature, original_rows))
    return {
        index: ("exact_id" if left.id == right.id else "unique_fixed_fields" if signatures[signature(left)] == 1 else None)
        for index, (left, right) in enumerate(pairs) if edit_pattern(left, right) == lane
    }


@lru_cache(maxsize=32_768)
def context_keys(background, situation):
    pair = (background, situation)
    result = {(field, previous.canon(value)) for field, value in zip(FIELDS[:2], pair)}
    result.update(("source_sentence", item) for text in pair for item in previous.sentence_hashes(text))
    return result


def graph_keys(row):
    identities = {("qa_identity_" + row.role, row.id), ("question", previous.canon(row.question))}
    identities.update(("provider_" + key, value) for key, value in row.source_ids)
    identities.update(context_keys(row.background, row.situation))
    return {key for key in identities if key[1]}


def source_components(reserve, pairs):
    rows = reserve + [row for pair in pairs for row in pair]
    positions = range(len(rows))
    parent = list(positions)

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def link(a, b):
        # Pick the earlier source index as a deterministic representative.
        x, y = sorted((root(a), root(b)))
        parent[y] = x

    keys = [graph_keys(row) for row in rows]
    seen = {}
    for first in range(len(reserve), len(rows), 2):
        link(first, first + 1)
    for i, signature in enumerate(keys):
        for key in signature:
            link(i, seen.setdefault(key, i))
    grouped_keys, membership = defaultdict(set), defaultdict(set)
    for i, row in enumerate(rows):
        current = root(i)
        grouped_keys[current].update(keys[i])
        membership[current].add(row.role)
    commitments = {root_id: digest(wire(sorted(group))) for root_id, group in grouped_keys.items()}
    split = {idx: ("calibration" if int.from_bytes(sha256(SALT + seal.encode()).digest()[:8], "big") % 3 == 0 else "held")
             for idx, seal in commitments.items()}
    pair_roots = [root(i) for i in range(len(reserve), len(rows), 2)]
    require(all(idx == root(len(reserve) + 2 * i + 1) for i, idx in enumerate(pair_roots)),
            "Two publisher pair worlds separated in component construction")
    return pair_roots, membership, commitments, split


def sole_label(annotations):
    labels = set(map(literal, annotations))
    if len(labels) != 1 or not next(iter(labels)):
        return None
    return next(iter(labels))


def echo_positions(row, phrases):
    locations = [[] for _ in phrases]
    for field_index, field in enumerate((row.background, row.situation)):
        tokens = previous.words(field)
        for options, option in zip(locations, phrases):
            options.extend((field_index, i) for i in range(len(tokens) - len(option) + 1) if tokens[i:i+len(option)] == option)
    return locations


def echo_check(left, right, gold_left, gold_right):
    phrases = tuple(map(previous.words, (gold_left, gold_right)))
    if any(not phrase for phrase in phrases) or phrases[0] == phrases[1]:
        return "non_distinct_lexical_alternatives"
    positions = [echo_positions(row, phrases) for row in (left, right)]
    if any(len(place) != 1 for world in positions for place in world):
        return "not_unique_whole_word_echoes_in_both_worlds"
    order = []
    for [[a], [b]] in positions:
        if a[0] == b[0] and a[1] < b[1] + len(phrases[1]) and b[1] < a[1] + len(phrases[0]):
            return "alternative_echoes_overlap"
        order.append(a < b)
    return "eligible" if order[0] == order[1] else "order_changes_across_worlds"


def score_lane(pairs, admitted, pair_roots, reservations, commitments, roles, labels):
    counts, by_role = Counter(), Counter()
    selected = {}
    for i, match in admitted.items():
        if match is None:
            counts["ambiguous_pair_identity"] += 1
            continue
        counts[match] += 1
        group = pair_roots[i]
        if reservations[group]:
            counts["reserved_pair_union"] += 1
            counts.update("reserved_pair_" + flag for flag in reservations[group])
            continue
        counts["after_reservations"] += 1
        left, right = pairs[i]
        gl, gr = (sole_label(table[row.id]) for table, row in zip(labels, (left, right)))
        if gl is None or gr is None:
            counts["non_single_normalized_answer"] += 1
            continue
        counts["single_normalized_answer_each"] += 1
        if gl == gr:
            counts["same_answer"] += 1
            continue
        counts["opposite_normalized_answers"] += 1
        status = echo_check(left, right, gl, gr)
        counts[status] += 1
        if status == "eligible":
            by_role[roles[group]] += 1
            rank = digest(SALT + wire([left.id, right.id]))
            if group not in selected or rank < selected[group]:
                selected[group] = rank
    eligible_by_role = Counter(roles[idx] for idx in selected)
    result = dict.fromkeys(("ambiguous_pair_identity", "exact_id", "unique_fixed_fields", "reserved_pair_union",
                            "reserved_pair_train", "reserved_pair_dev", "reserved_pair_sciq", "reserved_pair_openbook",
                            "reserved_pair_eqasc", "after_reservations", "non_single_normalized_answer",
                            "single_normalized_answer_each", "same_answer", "opposite_normalized_answers",
                            "non_distinct_lexical_alternatives", "not_unique_whole_word_echoes_in_both_worlds",
                            "alternative_echoes_overlap", "order_changes_across_worlds", "eligible"), 0)
    result.update(counts)
    result.update({
        "eligible_pairs_by_role_before_component_cap": {key: by_role[key] for key in ("calibration", "held")},
        "eligible_components_by_role": {key: eligible_by_role[key] for key in ("calibration", "held")},
        "selected_pair_component_commitment_sha256": digest(wire(sorted((commitments[i], rank) for i, rank in selected.items()))),
    })
    return result


def blind_reservations(path):
    path_data = previous.checked(path, "archive")
    reserved, committees = [], {}
    with tarfile.open(fileobj=BytesIO(path_data), mode="r:*") as archive:
        for role, (member, size, expected, paragraphs, cases) in previous.MEMBERS.items():
            entry = archive.getmember(member)
            require(entry.isfile() and entry.size == size, "Archived reservation member has the wrong geometry")
            with archive.extractfile(entry) as file:
                body = file.read(size + 1)
            require(digest(body) == expected and len(body) == size, "Archived reservation member SHA mismatch")
            shape, rows = projected_rows(body, role)
            require(len(shape) == 1 and len(shape[0]) == paragraphs and len(rows) == cases,
                    "Archived reservation member cardinality changed")
            reserved.extend(rows)
            committees[role] = {"rows": cases, "member": member, "sha256": expected, "answers_removed_before_decode": cases}
    return reserved, committees


def pair_reservations(pairs, pair_roots, membership, comparators):
    flags = {group: {role for role in membership[group] if role in {"train", "dev"}} for group in set(pair_roots)}
    flat_rows = [row for pair in pairs for row in pair]
    coverage = {}
    for kind, check in COMPARATORS.items():
        path = comparators.get(kind)
        if path is None:
            coverage[kind] = {"status": "authenticated_projection_unavailable"}
            continue
        indices, metrics = previous.cross_scope(flat_rows, check(path))
        direct_pairs = {i // 2 for i in indices}
        components = {pair_roots[i] for i in direct_pairs}
        for group in components:
            flags[group].add(kind)
        metrics["direct_contrast_world_rows"] = metrics.pop("union_development_rows")
        coverage[kind] = {"status": "authenticated", "sha256": previous.PINS[kind][0], **metrics,
                          "direct_contrast_pairs": len(direct_pairs), "quarantined_contrast_components": len(components)}
    return flags, coverage


def analyze(reserve, originals, edits, label_loader, comparators):
    pairs = list(zip(originals, edits, strict=True))
    pair_roots, members, commitments, roles = source_components(reserve, pairs)
    flags, coverage = pair_reservations(pairs, pair_roots, members, comparators)
    labels = label_loader()
    counts = {"+".join(field for use, field in zip(bits, FIELDS) if use) or "none": 0 for bits in product((False, True), repeat=3)}
    for left, right in pairs:
        counts[edit_pattern(left, right)] += 1
    lanes = {lane: score_lane(pairs, correspondence(originals, pairs, lane), pair_roots, flags, commitments, roles, labels)
             for lane in LANES}
    for lane, count in lanes.items():
        admissible = count["exact_id"] + count["unique_fixed_fields"]
        require(admissible + count["ambiguous_pair_identity"] == counts[lane] and
                count["after_reservations"] + count["reserved_pair_union"] == admissible and
                count["non_single_normalized_answer"] + count["single_normalized_answer_each"] == count["after_reservations"] and
                count["same_answer"] + count["opposite_normalized_answers"] == count["single_normalized_answer_each"] and
                sum(count[x] for x in ("non_distinct_lexical_alternatives", "not_unique_whole_word_echoes_in_both_worlds",
                                       "alternative_echoes_overlap", "order_changes_across_worlds", "eligible")) == count["opposite_normalized_answers"],
                "Source attrition counts do not reconcile")
    calibration, held = (lanes["situation"]["eligible_components_by_role"][role] for role in ("calibration", "held"))
    meets = calibration >= 24 and held >= 72
    return {
        "source_only_decision": ("close_primary_below_component_floor" if not meets else "primary_size_pass_pending_source_review"
                                 if all(kind in comparators for kind in COMPARATORS) else "primary_size_pass_missing_required_reservations"),
        "primary_lane": "situation",
        "primary_floor": {"calibration": 24, "held": 72},
        "publisher_pairs": len(pairs),
        "same_cross_side_qa_id_pairs": sum(left.id == right.id for left, right in pairs),
        "changed_field_patterns": dict(counts),
        "lanes": lanes,
        "contrast_components": len(flags),
        "largest_contrast_component_pairs": max(Counter(pair_roots).values(), default=0),
        "all_connected_components": len(members),
        "reservation_components_and_pairs_nonexclusive": {
            k: {"components": sum(k in status for status in flags.values()), "pairs": sum(k in flags[group] for group in pair_roots)}
            for k in ("train", "dev", *COMPARATORS)
        },
        "reservation_union": {"components": sum(bool(status) for status in flags.values()),
                              "pairs": sum(bool(flags[group]) for group in pair_roots)},
        "contrast_component_role_commitment_sha256": digest(wire(sorted((commitments[i], roles[i]) for i in flags))),
        "published_context_provider_ids": sum(bool(row.source_ids) for row in (*originals, *edits)),
        "external_reservations": coverage,
    }


def census(paths, archive, comparators):
    require(digest((HERE / "SOURCE_PROTOCOL.md").read_bytes()) == PROTOCOL, "Frozen source prospect changed")
    require(digest((E311 / "SOURCE_CENSUS_E311.safe.json").read_bytes()) == PRIOR_RECEIPT, "Historical reservation receipt changed")
    raw = {side: authenticated_member(paths[side], side) for side in PUBLISHER_MEMBERS}
    original_shape, originals = projected_rows(raw["original"], "original")
    edit_shape, edits = projected_rows(raw["edit"], "edit")
    require(original_shape == edit_shape and len(originals) == len(edits) == 974,
            "Publisher pairing hierarchy or 974-row census changed")
    reserve, reserve_members = blind_reservations(archive)
    result = analyze(reserve, originals, edits,
                     lambda: (owner_labels(raw["original"], originals), owner_labels(raw["edit"], edits)), comparators)
    result.update({
        "study": "kam-ropes-authored-contrast-source-v1",
        "protocol_sha256": PROTOCOL,
        "author_revision": UPSTREAM,
        "publisher_members": {
            side: {"path": member, "bytes": size, "git_blob": blob, "sha256": digest(raw[side])}
            for side, (member, size, blob) in PUBLISHER_MEMBERS.items()
        },
        "equal_publisher_nested_geometry": True,
        "unique_nonempty_ids_each_publisher_side": True,
        "publisher_nested_geometry": {"articles": len(original_shape), "paragraphs": sum(map(len, original_shape)),
                                      "qas_per_paragraph_counts": dict(sorted(Counter(q for a in original_shape for q in a).items()))},
        "source_history_archive_sha256": previous.PINS["archive"][0],
        "source_history_e311_sha256": PRIOR_RECEIPT,
        "source_history_reservations": reserve_members,
        "beyond_registered_comparators": {"unjoined_project_scopes": ["WIQA E319", "QuaRTz E334", "untracked corpora"],
                                          "reason": "No authenticated row-level comparators from these scopes were supplied to this census."},
        "source_worker_identity_known": False,
        "encoder_pretraining_overlap_known": False,
        "independent_semantic_review_run": False,
        "prompts_exported": False,
        "model_scored": False,
        "code_sha256": {"source_census.py": digest(Path(__file__).read_bytes()), "audit_e311.py": digest((E311 / "audit_e311.py").read_bytes())},
    })
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("original", "edit", "archive", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    for name in COMPARATORS:
        parser.add_argument("--" + name, type=Path)
    config = parser.parse_args()
    try:
        result = census({side: getattr(config, side) for side in PUBLISHER_MEMBERS}, config.archive,
                        {name: getattr(config, name) for name in COMPARATORS if getattr(config, name) is not None})
        raw = (json.dumps(result, sort_keys=True, indent=2) + "\n").encode()
        destination = os.open(config.out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(destination, "wb") as file:
            file.write(raw)
    except SourceError as exc:
        parser.exit(1, f"Source census stopped: {exc}\n")
    except (KeyError, TypeError, ValueError, OSError, tarfile.TarError):
        parser.exit(1, "Source census stopped: could not authenticate or parse a source input.\n")
    print("Aggregate authored-contrast source receipt SHA-256", digest(raw))


if __name__ == "__main__":
    main()
