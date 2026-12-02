"""Owner-only offline DREAM development projection. No network, labels or model I/O."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha1, sha256
from itertools import permutations
import json
import os
from pathlib import Path
from stat import S_ISREG
from unicodedata import normalize


HERE = Path(__file__).resolve().parent
STUDY = "kam-e361-dream-official-dev-native-v1"
SERVING = "kam-e361-dream-e359-parity-prospect-v1"
LOCK_SHA = "5f6b7985bb7a7818e85ae6542bbcc1b482db6ee55be85035ad7e48fe1474753f"
PROSPECT_SHA = "31fd8647d10fe39de9162b8b2569636fab969f1ece0bcbfed0682f20073405eb"
BLOB = "cb547882f523ac03d48a1e7ebd36b23d9b646061"
COMMIT = "bb64644c209cb6497bb9e13244fbf220c900a740"
BYTE_COUNT = 1_097_827
DIALOGUES, QUESTIONS = 1288, 2040
AUTH = "authorized-owner-local-E361-dev-blob-blind-project"
ROLE_DOMAIN = b"kam-e361/e359-component-role-v1\0"
PARITY_COUNTS = (192, 384, 300)
PLANS = ("full", "hide-dialogue")
LETTERS = "ABC"
LAYOUTS = tuple(permutations(range(3)))
INSTRUCTION = "Choose the answer that best fits the question. Reply with the single letter A, B, or C."


class Stop(ValueError):
    pass


def require(condition, label):
    if not condition:
        raise Stop(label)


def digest(data):
    return sha256(data).hexdigest()


def encode(data):
    return json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode("utf-8") + b"\n"


def object_fields(pairs):
    fields = {}
    for key, value in pairs:
        require(key not in fields, "duplicate-json-field")
        fields[key] = value
    return fields


def reject_constant(_):
    raise Stop("nonstandard-json-constant")


def read_json(data):
    try:
        return json.loads(data.decode("utf-8", errors="strict"),
                          object_pairs_hook=object_fields, parse_constant=reject_constant)
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
        raise Stop("invalid-source-json") from None


def git_blob(data):
    return sha1(b"blob " + str(len(data)).encode("ascii") + b"\0" + data).hexdigest()


def read_exact_body(path, expected_bytes=BYTE_COUNT, expected_blob=BLOB):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as staged:
        info = os.fstat(staged.fileno())
        require(S_ISREG(info.st_mode) and info.st_uid == os.getuid() and info.st_mode & 0o077 == 0,
                "owner-private-regular-dev-blob-required")
        require(info.st_size == expected_bytes, "dev-blob-byte-count-changed")
        data = staged.read(expected_bytes + 1)
    require(len(data) == expected_bytes and git_blob(data) == expected_blob, "dev-git-blob-identity-changed")
    return data


def text_field(value, limit):
    require(type(value) is str and value.strip() and "\x00" not in value, "invalid-native-text-field")
    try:
        size = len(value.encode("utf-8", errors="strict"))
    except UnicodeEncodeError:
        raise Stop("invalid-native-unicode-field") from None
    require(size <= limit, "native-text-field-over-cap")
    return value


def normalized(text):
    return " ".join(normalize("NFKC", text).casefold().split())


class Components:
    def __init__(self, count):
        self.parent = list(range(count))

    def root(self, value):
        while self.parent[value] != value:
            self.parent[value] = self.parent[self.parent[value]]
            value = self.parent[value]
        return value

    def union(self, first, second):
        a, b = self.root(first), self.root(second)
        self.parent[max(a, b)] = min(a, b)

    def merge_shared(self, mapping):
        for members in mapping.values():
            anchor = min(members)
            for member in members:
                self.union(anchor, member)

    def groups(self, dialogue_indexes):
        grouped = defaultdict(list)
        for ordinal, dialogue in enumerate(dialogue_indexes):
            grouped[self.root(dialogue)].append(ordinal)
        return sorted(grouped.values(), key=lambda ordinals: ordinals[0])


def blind_records(raw, expected_dialogues, expected_questions):
    require(type(raw) is list and len(raw) == expected_dialogues, "official-development-dialogue-count-changed")
    seen_ids = set()
    projection, parent_dialogues = [], []
    dialogues, complete_items, bare_questions = (defaultdict(set) for _ in range(3))
    repeated_option_rows = 0
    for dialogue_index, native in enumerate(raw):
        require(type(native) is list and len(native) == 3, "invalid-native-dialogue-record")
        turns, questions, identifier = native
        require(type(turns) is list and 1 <= len(turns) <= 64 and
                type(questions) is list and 1 <= len(questions) <= 16,
                "invalid-dialogue-turn-or-question-roster")
        source_id = text_field(identifier, 1024)
        require(source_id not in seen_ids, "duplicate-author-dialogue-id")
        seen_ids.add(source_id)
        exact_turns = [text_field(turn, 32768) for turn in turns]
        require(sum(len(turn.encode("utf-8")) for turn in exact_turns) <= 65536, "dialogue-over-byte-cap")
        dialogues[tuple(map(normalized, exact_turns))].add(dialogue_index)
        for item in questions:
            require(type(item) is dict and set(item) == {"question", "choice", "answer"}, "unknown-question-fields")
            require(type(item["answer"]) is str, "co_located_answer_field_type_changed")
            question = text_field(item["question"], 8192)
            require(type(item["choice"]) is list and len(item["choice"]) == 3, "incorrect-author-option-count")
            options = [text_field(choice, 8192) for choice in item["choice"]]
            ordinal = len(projection)
            projection.append({"ordinal": ordinal, "turns": exact_turns, "question": question, "options": options})
            parent_dialogues.append(dialogue_index)
            stem = normalized(question)
            complete_items[(stem, tuple(sorted(map(normalized, options))))].add(dialogue_index)
            bare_questions[stem].add(dialogue_index)
            repeated_option_rows += int(len(set(options)) < 3)
    require(len(projection) == expected_questions, "official-development-question-count-changed")

    primary = Components(expected_dialogues)
    primary.merge_shared(dialogues)
    primary.merge_shared(complete_items)
    primary_groups = primary.groups(parent_dialogues)
    primary.merge_shared(bare_questions)
    stem_groups = primary.groups(parent_dialogues)
    counts = {
        "dialogues": expected_dialogues, "questions": expected_questions,
        "normalized_duplicate_dialogue_keys": sum(len(v) > 1 for v in dialogues.values()),
        "cross_dialogue_complete_item_duplicate_keys": sum(len(v) > 1 for v in complete_items.values()),
        "cross_dialogue_bare_question_duplicate_keys": sum(len(v) > 1 for v in bare_questions.values()),
        "rows_with_repeated_exact_choice_text": repeated_option_rows,
        "primary_components": len(primary_groups), "largest_primary_component_questions": max(map(len, primary_groups)),
        "bare_stem_sensitivity_components": len(stem_groups),
        "largest_bare_stem_sensitivity_component_questions": max(map(len, stem_groups)),
    }
    require(sum(map(len, primary_groups)) == sum(map(len, stem_groups)) == expected_questions,
            "group_denominator_changed")
    return projection, primary_groups, stem_groups, counts


def split_roles(groups, sensitivity_groups, counts=PARITY_COUNTS):
    fit, calibration, required_assessment = counts
    role_counts = {"slope_fit": fit, "calibration": calibration, "assessment": len(groups) - fit - calibration}
    if role_counts["assessment"] < required_assessment:
        return {"status": "closed_insufficient_primary_groups", "roles": {}, "role_counts": {}}
    ordered = sorted(groups, key=lambda members: digest(ROLE_DOMAIN + BLOB.encode("ascii") + b"\0" + encode(members)))
    roles = {"slope_fit": ordered[:fit], "calibration": ordered[fit:fit + calibration],
             "assessment": ordered[fit + calibration:]}
    all_ordinals = [ordinal for values in roles.values() for members in values for ordinal in members]
    require(sorted(all_ordinals) == list(range(len(all_ordinals))) and
            all(len(roles[role]) == size for role, size in role_counts.items()), "disjoint_role_census_failed")
    by_ordinal = {ordinal: key for key, values in roles.items() for members in values for ordinal in members}
    crossings = sum(len({by_ordinal[i] for i in component}) > 1 for component in sensitivity_groups)
    sensitivity = len(sensitivity_groups) - fit - calibration
    return {
        "status": ("provisional_roles_need_dependence_review" if sensitivity < required_assessment
                   else "fixed_eligible_blind_role_roster"),
        "roles": roles, "role_counts": role_counts,
        "component_cross_role_stem_sensitivity_count": crossings,
        "assessment_capacity_under_bare_stem_sensitivity": max(0, sensitivity),
    }


def views(row):
    require(type(row) is dict and set(row) == {"ordinal", "turns", "question", "options"}, "blind_row_schema_changed")
    dialogue = "\n".join(row["turns"])
    question = row["question"]
    for mode in PLANS:
        query = "Q: " + question + "\nA:"
        prefix = "Dialogue:\n" + dialogue + "\n\n" + query if mode == "full" else query
        for slot, option in enumerate(row["options"]):
            yield mode, slot, prefix, prefix + " " + option
    for layout in LAYOUTS:
        displayed = "\n".join(f"{letter}. {row['options'][option]}" for letter, option in zip(LETTERS, layout))
        prefix = "\n\n".join((INSTRUCTION, "Dialogue:\n" + dialogue, "Question:\n" + question, displayed, "Answer:"))
        yield "letter-" + "".join(map(str, layout)), -1, prefix, None


def attest():
    require(digest((HERE / "PROSPECTIVE_E361.md").read_bytes()) == PROSPECT_SHA and
            digest((HERE / "SOURCE_LOCK_E361.json").read_bytes()) == LOCK_SHA, "immutable_e361_registration_changed")
    lock = read_json((HERE / "SOURCE_LOCK_E361.json").read_bytes())
    acq = lock["acquisition"]
    require(lock["study"] == STUDY and lock["serving_prospect"] == SERVING and
            (acq["commit"], acq["dev_git_blob_sha1"], acq["dev_payload_bytes"],
             acq["development_dialogues"], acq["development_questions"]) ==
            (COMMIT, BLOB, BYTE_COUNT, DIALOGUES, QUESTIONS) and acq["dev_payload_sha256"] is None,
            "source_registration_identity_changed")


def seal(path, data):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as writer:
        writer.write(data)
        writer.flush()
        os.fsync(writer.fileno())
    return digest(data)


def run(args):
    require(args.authorization == AUTH, "owner_local_projection_authorization_required")
    attest()
    raw = read_exact_body(args.owner_blob)
    object_digest = digest(raw)
    rows, groups, alternative, counts = blind_records(read_json(raw), DIALOGUES, QUESTIONS)
    roles = split_roles(groups, alternative)
    out = args.output
    out.mkdir(mode=0o700)
    owner = out / "owner-private"
    owner.mkdir(mode=0o700)
    prompt_pin = seal(owner / "blind-prompts.owner.json", encode(rows))
    group_pin = seal(owner / "grouping.owner.json", encode({"primary": groups, "bare_stem": alternative}))
    parity_pin = seal(owner / "parity-roles.owner.json", encode(roles))
    safe = {
        "study": STUDY, "serving_prospect": SERVING, "status": "official_dev_blind_source_qualified",
        "protocol_sha256": PROSPECT_SHA, "source_lock_sha256": LOCK_SHA, "author_commit": COMMIT,
        "git_blob_sha1": BLOB, "source_sha256": object_digest, "source_bytes": len(raw),
        "group_counts": counts, "parity_role_status": roles["status"], "parity_role_counts": roles["role_counts"],
        "blind_prompt_sha256": prompt_pin, "owner_grouping_sha256": group_pin, "owner_parity_roles_sha256": parity_pin,
        "author_answer_field_seen_by_trusted_parser": True, "native_key_derived_or_written": False,
        "training_test_or_annotation_body_opened": False, "native_rows_or_text_exported": False,
    }
    return seal(out / "source.safe.json", encode(safe))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--owner-blob", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--authorization", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    try:
        print(run(args))
    except Stop as failure:
        raise SystemExit(f"E361 source projector stopped: {failure}") from None
    except (OSError, TypeError, KeyError, UnicodeError, RecursionError):
        raise SystemExit("E361 source projector stopped at a private path, encoding or schema gate.") from None


if __name__ == "__main__":
    main()
