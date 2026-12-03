"""Count exact two-answer conflict support and source families in NatConfQA v1.0."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha1, sha256
import json
from pathlib import Path
import unicodedata


COMMIT = "71864ed8d3913b879e9032755458cd411084c6b5"
RELEASE = (
    "data/v1.0/ContraQA.json", 25734414, "64c8bbd71d4fbc767e3b37bd6f6fe99c541e70ab",
    "49829eae8af04be047bbad8fbfa3ad2dbb3bde026ef3d26c6c0768bf82b7ae60",
)
CONFLICTS = (
    "raw_data/healthver_climate-fever_conflcits_with_questions_and_answers.json", 1240750,
    "6f3eff36909ded724aaf84778537d21651a6b279", "1c40051d2b4ae03dab6672773d9851e8087c84c1273f10a835b99fe553855c3b",
)
ROLE_MINIMUM = 24
ROLES = ("development", "calibration", "assessment")


def pinned_json(path, specification):
    member, size, git_blob, digest = specification
    with path.open("rb") as source:
        data = source.read(size + 1)
    if (len(data) != size or sha256(data).hexdigest() != digest
            or sha1(f"blob {size}\0".encode() + data).hexdigest() != git_blob):
        raise ValueError(f"the input did not match the immutable publisher member {member}")
    return json.loads(data), {"member": member, "bytes": size, "git_blob_sha1": git_blob, "sha256": digest}


def normalize(text):
    if not isinstance(text, str):
        raise ValueError("the author field was not a Unicode string")
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def features(row):
    """Join on everything shown, even if a passage was not marked as evidence."""
    topic = row["raw_sample"]
    return [
        ("topic", row["topic_id"]),
        ("claim-id", topic["claim_id"]),
        ("claim", normalize(topic["claim"])),
        ("question", normalize(row["question"])),
        *(("passage", normalize(passage)) for passage in row["paragraphs"]),
        *(("evidence", normalize(evidence["text"])) for evidence in row["evidences"]),
    ]


def components(rows):
    links = list(range(len(rows)))
    last = {}

    def root(i):
        while links[i] != i:
            links[i] = links[links[i]]
            i = links[i]
        return i

    for i, row in enumerate(rows):
        for key in features(row):
            if not key[1]:
                continue
            prior = last.setdefault(key, i)
            links[root(i)] = root(prior)
    return [root(i) for i in range(len(rows))]


def answer_inventory(row):
    raw = row["answers"]
    pair = row["conflicting_answer_pairs"]
    if len(raw) != 2 or pair not in ([[0, 1]], [[1, 0]]):
        return None
    payloads = [answer["answer"] for answer in raw]
    if row["question_type"] == "boolean":
        valid = all(type(payload) is bool for payload in payloads) and payloads[0] != payloads[1]
    else:
        texts = [normalize(payload) for payload in payloads]
        valid = all(texts) and texts[0] != texts[1]
    return raw if valid else None


def numbering_bases(inventory, evidence_count):
    indices = [index for answer in inventory for index in answer["evidence_ids"]]
    if any(type(index) is not int for index in indices):
        raise ValueError("a recorded answer refers to a noninteger original evidence index")
    return tuple(base for base in (0, 1) if all(0 <= index - base < evidence_count for index in indices))


def support_map(inventory, row, base):
    passages = [normalize(passage) for passage in row["paragraphs"]]
    evidence = row["evidences"]
    supports, exact = [], []
    for answer in inventory:
        seen, located = set(), set()
        for index in answer["evidence_ids"]:
            item = evidence[index - base]
            paragraph = item["paragraph_id"]
            if type(paragraph) is not int or not 0 <= paragraph < len(passages) or not passages[paragraph]:
                raise ValueError("linked evidence refers to an unlocatable publisher passage")
            # Duplicate paragraph bodies cannot serve as two exclusive pieces of evidence.
            body = passages[paragraph]
            seen.add(body)
            text = normalize(item["text"])
            if text and text in body:
                located.add(body)
        supports.append(seen)
        exact.append(located)
    return supports, exact, set(passages) - {""}


def audit_sidecar(rows, raw):
    side = {entry["claim_id"]: entry for entry in raw if entry["dataset_name"] == "climate-fever"}
    if len(raw) != 89 or len(side) != 57:
        raise ValueError("the original annotated conflict sidecar has the wrong known family counts")
    by_topic, amended_passages = {}, set()
    for row in rows:
        if row["answer_type"] != "Conflict":
            continue
        original = row["raw_sample"]
        claim_id = original["claim_id"]
        prior = side[claim_id]
        if any(prior[field] != original[field] for field in ("claim", "evidences", "wh_question")):
            raise ValueError("a finalized conflict lost its exact sidecar claim, evidence or question")
        by_topic[row["topic_id"]] = claim_id
        if prior["paragraphs"] != original["paragraphs"]:
            amended_passages.add(claim_id)
    if len(by_topic) != len(side) or set(by_topic.values()) != set(side):
        raise ValueError("final and original Climate-FEVER conflict topic families differ")
    return len(side), len(amended_passages)


def census(release, raw):
    published = release["ContraQA"]
    kind_counts = Counter(row["answer_type"] for row in published)
    if (release["version"] != "v1.0" or kind_counts != {"Support": 408, "Conflict": 269, "Neutral": 178}
            or len({row["question_id"] for row in published}) != len(published)):
        raise ValueError("unexpected release version, answer categories or question identities")
    climate = [row for row in published if row["topic_id"].startswith("climate-fever.")]
    if len(climate) != 601 or any(row["raw_sample"]["dataset_name"] != "climate-fever" for row in climate):
        raise ValueError("the non-biomedical source lane disagrees with published ancestry")
    side_topics, updated_paragraphs = audit_sidecar(climate, raw)
    groups = components(climate)
    stages = ["climate_all", "climate_conflict", "two_conflicting_answers", "stable_reference_mapping",
              "linked_exclusive_both", "located_exclusive_both", "located_disjoint_and_unlinked_control"]
    numbering = Counter()
    stats = {name: {"rows": 0, "topics": set(), "components": set(), "wh": 0, "wh_components": set()}
             for name in stages}

    def count(name, row, group):
        stage = stats[name]
        stage["rows"] += 1
        stage["topics"].add(row["topic_id"])
        stage["components"].add(group)
        if row["question_type"] != "boolean":
            stage["wh"] += 1
            stage["wh_components"].add(group)

    for row, group in zip(climate, groups):
        count("climate_all", row, group)
        if row["answer_type"] != "Conflict":
            continue
        count("climate_conflict", row, group)
        inventory = answer_inventory(row)
        if inventory is None:
            continue
        count("two_conflicting_answers", row, group)
        bases = numbering_bases(inventory, len(row["evidences"]))
        if not bases:
            numbering["no_single_legal_base"] += 1
            continue
        mapped = [support_map(inventory, row, base) for base in bases]
        if any(answer_geometry != mapped[0] for answer_geometry in mapped[1:]):
            numbering["both_bases_disagree_at_passage_level"] += 1
            continue
        description = {(0,): "zero_only", (1,): "one_only", (0, 1): "both_bases_agree"}
        numbering[description[bases]] += 1
        count("stable_reference_mapping", row, group)
        (left, right), (located_left, located_right), carrier = mapped[0]
        if not (left - right and right - left):
            continue
        count("linked_exclusive_both", row, group)
        if not (located_left - right and located_right - left):
            continue
        count("located_exclusive_both", row, group)
        if not left.intersection(right) and carrier - left - right:
            count("located_disjoint_and_unlinked_control", row, group)

    counts = {name: {key: len(value) if isinstance(value, set) else value for key, value in stage.items()}
              for name, stage in stats.items()}
    needed = len(ROLES) * ROLE_MINIMUM
    if counts["located_disjoint_and_unlinked_control"]["components"] >= needed:
        status = "size-pass-needs-semantic-history-and-layout-qualification"
    else:
        status = "source-capacity-miss"
    return {"study": "kam-natconfqa-climate-conflict-source-v1", "publisher_commit": COMMIT,
            "release_rows": len(published), "release_answer_type_counts": dict(kind_counts),
            "excluded_non_climate_rows": len(published) - len(climate),
            "original_conflict_sidecar_rows": len(raw), "sidecar_climate_claims": side_topics,
            "sidecar_paragraph_lists_different_from_final_embedded_source": updated_paragraphs,
            "largest_climate_component_rows": max(Counter(groups).values()), "stages": counts,
            "two_answer_reference_numbering_outcomes": dict(numbering),
            "roles": list(ROLES), "required_each": ROLE_MINIMUM, "required_total": needed,
            "status": status, "roles_assigned": False, "model_executed": False,
            "semantic_qualification_run": False, "prior_history_joined": False,
            "public_raw_rows_emitted": False}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--publisher-release", type=Path, required=True)
    parser.add_argument("--original-conflicts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    release, release_pin = pinned_json(args.publisher_release, RELEASE)
    conflicts, conflict_pin = pinned_json(args.original_conflicts, CONFLICTS)
    receipt = census(release, conflicts)
    receipt["source_members"] = {"published_release": release_pin, "original_conflict_sidecar": conflict_pin}
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(receipt, handle, indent=2, sort_keys=True)
        handle.write("\n")


if __name__ == "__main__":
    main()
