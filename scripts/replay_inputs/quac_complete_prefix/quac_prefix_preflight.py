#!/usr/bin/env python3
"""Count exact QuAC witness/prefix configurations without writing private rows."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import itertools
import json
import os
from pathlib import Path
import re
import sys
from types import ModuleType


STUDY = "kam-quac-complete-prefix-source-preflight-v1"
E518_MANIFEST = "1e70ee921e66c3da451b5a737b59cebedb1fdf490c83077dea83be964a0eb2d9"
E518_RECEIPT = "98885fab4b7e2c4e9990844a5dcdf82d47845e71140553c0ac754d8658c78228"
E518_PROTOCOL = "847c9950817a0561c7b8945ad6641ccac2deb9d127ac5ce7b262eaf85d37c19f"
E518_REVIEW = "691fd9707611f866d90c39c6c200e088f811f5c85cbc99d4bbee4c3c1d485bfb"
E518_FILES = {"PROSPECTIVE_E518.md", "REVIEW_BRIEF_E518.md", "README.md", "history_e518.py",
              "fixture_e518.py", "GENERATED_E518.safe.json"}
E515_MANIFEST = "0c247604eedb3c9cc3f65681f9f31952180699d50bf68bb18fc2cff501db0af0"
E515_FILES = {"README.md", "PROSPECTIVE_E515.md", "census_e515.py", "capture_e515.py",
              "fixture_e515.py", "generated.safe.json"}
PHASES = ("repeat", "complete-prefix")
PROVISIONAL_GROUP_FLOOR = 200
PROTOCOL_SHA256 = "39599faec560eb3dab4acd41422b25845800d1e7f3996f751746c2f295d072bf"
REASONS = (
    "repeated_or_empty_question", "same_normalized_question", "invalid_complete_history",
    "no_exact_primary_span", "same_normalized_primary_payload", "overlapping_primary_spans",
    "protected_span_seen_in_history", "protected_title_echo", "protected_history_echo",
    "protected_current_question_echo",
)


def require(condition, reason):
    if not condition:
        raise ValueError(f"quac-preflight-{reason}")


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


@dataclass(frozen=True)
class Endpoint:
    dialogue: int
    position: int
    question: str
    normalized_question: str
    primary: tuple[int, int] | None
    protected: tuple[tuple[int, int], ...]
    protected_answers: frozenset[str]
    primary_answer: str | None
    locally_unique_question: bool
    legacy_blocks: frozenset[int]


@dataclass(frozen=True)
class Dialogue:
    group: int
    visible_title: tuple[str, str]
    raw_section: str
    normalized_body: str
    endpoints: tuple[Endpoint, ...]
    history: tuple
    legacy_block_payloads: tuple[str, ...]


def dialogues(archive, old):
    sections = old.load_sections(archive)
    groups = old.make_groups(sections)
    result = []
    for article in archive["data"]:
        for paragraph in article["paragraphs"]:
            index = len(result)
            section = sections[index]
            raw_turns = paragraph["qas"]
            require(len(section.turns) == len(raw_turns), "publisher-dialogue-roster")
            counts = Counter(turn.question for turn in section.turns)
            context = paragraph["context"]
            tokens, block_payloads = old.block_roster(section.body, 12, 0)
            sentinel = re.search(r"(?<!\S)CANNOTANSWER\s*\Z", context)
            endpoints, history = [], []
            for position, (turn, raw) in enumerate(zip(section.turns, raw_turns, strict=True)):
                require(turn.ident == raw["id"], "original-turn-join")
                question = raw["question"]
                protected = tuple(sorted(set(span for span in (turn.span, *turn.alternatives) if span is not None)))
                protected_answers = frozenset(old.normalized(section.body[slice(*span)]) for span in protected)
                primary_answer = old.normalized(section.body[slice(*turn.span)]) if turn.span is not None else None
                endpoints.append(Endpoint(index, position, question, turn.question, turn.span, protected,
                                          protected_answers, primary_answer, counts[turn.question] == 1,
                                          old.block_set(turn.span, tokens)))
                if len(history) != position or not turn.question:
                    continue
                raw_answer = raw["orig_answer"]
                if turn.span is not None:
                    require(section.body[slice(*turn.span)] == raw_answer["text"], "native-prefix-span")
                    history.append((question, raw_answer["text"], turn.span))
                elif (sentinel is not None and isinstance(raw_answer, dict) and raw_answer.get("text") == "CANNOTANSWER"
                      and type(raw_answer.get("answer_start")) is int and raw_answer["answer_start"] == sentinel.start()):
                    history.append((question, "CANNOTANSWER", None))
            result.append(Dialogue(groups[index], (section.article, section.name), context,
                                   old.normalized(section.body), tuple(endpoints), tuple(history), block_payloads))
    require(len(result) == len(sections), "publisher-section-roster")
    return result


def prefix(dialogue, position):
    """Every verbatim native Q/A before position, or None after the first invalid turn."""
    return dialogue.history[:position] if len(dialogue.history) >= position else None


def shown_prefix(history):
    return tuple((question, answer) for question, answer, _ in history)


def overlaps(first, second):
    return max(first[0], second[0]) < min(first[1], second[1])


def echoes(fields, answers, normalize):
    haystacks = tuple(f" {normalize(field)} " for field in fields)
    return any(f" {answer} " in field for field in haystacks for answer in answers)


def pair_reasons(left, first, left_prefix, right, second, right_prefix, normalize):
    require(left.visible_title == right.visible_title and left.raw_section == right.raw_section,
            "unequal-shared-visible-source")
    if left_prefix is not None and right_prefix is not None:
        require(shown_prefix(left_prefix) == shown_prefix(right_prefix), "unequal-complete-common-prefix")
    answers = first.protected_answers | second.protected_answers
    spans = set(first.protected) | set(second.protected)
    history = (*left_prefix, *right_prefix) if left_prefix is not None and right_prefix is not None else ()
    checks = (
        not (first.normalized_question and second.normalized_question
             and first.locally_unique_question and second.locally_unique_question),
        first.normalized_question == second.normalized_question,
        left_prefix is None or right_prefix is None,
        first.primary is None or second.primary is None,
        first.primary_answer is not None and first.primary_answer == second.primary_answer,
        first.primary is not None and second.primary is not None and overlaps(first.primary, second.primary),
        any(overlaps(previous, target) for _, _, previous in history if previous is not None for target in spans),
        echoes(left.visible_title, answers, normalize),
        echoes((field for question, answer, _ in history for field in (question, answer)), answers, normalize),
        echoes((first.question, second.question), answers, normalize),
    )
    return tuple(reason for reason, fail in zip(REASONS, checks, strict=True) if fail)


def rounds_band(rounds):
    if rounds <= 2:
        return str(rounds)
    return "3-5" if rounds <= 5 else "6+"


def count_occurrences(normalized_body, normalized_answer):
    # Lookahead counts overlapping normalized word sequences at their token boundaries.
    return sum(1 for _ in re.finditer(r"(?= " + re.escape(normalized_answer) + r" )", f" {normalized_body} "))


def legacy_geometry(left, first, second):
    a, b = first.legacy_blocks, second.legacy_blocks
    aa, bb = a - b, b - a
    payloads = left.legacy_block_payloads
    if (not (1 <= len(a) <= 5 and 1 <= len(b) <= 5 and aa and bb) or len(payloads) - len(a | b) < 2
            or {payloads[index] for index in aa} & {payloads[index] for index in bb}):
        return "outside"
    return "strong" if min(len(aa), len(bb)) >= 2 else "ordinary"


@dataclass(frozen=True)
class SelectedPair:
    priority: tuple[int, bytes]
    tier: str
    prefix_rounds: int
    omits_from_later: int
    primary_answers: tuple[str, str]
    article: str
    legacy_geometry: str


class Tally:
    def __init__(self):
        self.pairs = Counter()
        self.reasons = Counter(dict.fromkeys(REASONS, 0))
        self.selected = {}
        self.any_group = defaultdict(set)

    def record(self, left, first, left_prefix, right, second, right_prefix, tier, normalize):
        self.pairs[f"candidate_{tier}"] += 1
        reasons = pair_reasons(left, first, left_prefix, right, second, right_prefix, normalize)
        if reasons:
            self.reasons.update(reasons)
            return
        require(left.group == right.group, "different-inherited-source-components")
        self.pairs[f"eligible_{tier}"] += 1
        self.any_group[tier].add(left.group)
        # No outcome, width, answer lengths, or payload features enter this within-component order.
        key = (int(tier == "intervening"), sha256(canonical([STUDY, first.dialogue, first.position,
                                                               second.dialogue, second.position])).digest())
        if left.group not in self.selected or key < self.selected[left.group].priority:
            omitted = second.position - first.position if first.dialogue == second.dialogue else 0
            self.selected[left.group] = SelectedPair(
                key, tier, len(left_prefix), omitted, (first.primary_answer, second.primary_answer),
                left.normalized_body, legacy_geometry(left, first, second),
            )

    def report(self, tiers):
        selected_tiers = Counter(row.tier for row in self.selected.values())
        selected_rounds = Counter(rounds_band(row.prefix_rounds) for row in self.selected.values())
        legacy = Counter(row.legacy_geometry for row in self.selected.values())
        omissions = tuple(row.omits_from_later for row in self.selected.values())
        duplicate = sum(any(count_occurrences(row.article, answer) > 1 for answer in row.primary_answers)
                        for row in self.selected.values())
        return {
            "candidate_physical_pairs_by_tier": {tier: self.pairs[f"candidate_{tier}"] for tier in tiers},
            "eligible_physical_pairs_by_tier": {tier: self.pairs[f"eligible_{tier}"] for tier in tiers},
            "eligible_components_by_tier_before_joint_choice": {tier: len(self.any_group[tier]) for tier in tiers},
            "components_with_witness_pair": len(self.selected),
            "selected_component_tier_counts": {tier: selected_tiers[tier] for tier in tiers},
            "selected_common_prefix_round_bands": {band: selected_rounds[band] for band in ("0", "1", "2", "3-5", "6+")},
            "selected_later_native_turns_omitted_total_including_earlier_target": sum(omissions),
            "selected_intervening_native_turns_omitted_total_excluding_earlier_target": sum(max(0, n - 1) for n in omissions),
            "selected_legacy_12_whitespace_block_sensitivity": {tier: legacy[tier] for tier in ("ordinary", "strong", "outside")},
            "selected_components_with_either_primary_wording_repeated_in_source": duplicate,
            "overlapping_mechanical_rejection_counts": dict(self.reasons),
        }


def repeat_counts(native, normalize):
    source_records = defaultdict(list)
    for ordinal, dialogue in enumerate(native):
        source_records[(*dialogue.visible_title, dialogue.raw_section)].append(ordinal)
    duplicate_sources = [indices for indices in source_records.values() if len(indices) > 1]
    shared_prefixes = Counter()
    no_complete_prefix = 0
    tally = Tally()
    for indices in duplicate_sources:
        occurrences = defaultdict(list)
        for index in indices:
            dialogue = native[index]
            for endpoint in dialogue.endpoints:
                history = prefix(dialogue, endpoint.position)
                if history is None:
                    no_complete_prefix += 1
                else:
                    occurrences[shown_prefix(history)].append((dialogue, endpoint, history))
        for visible, candidates in occurrences.items():
            if len({endpoint.dialogue for _, endpoint, _ in candidates}) < 2:
                continue
            tier = "nonempty" if visible else "empty"
            shared_prefixes[tier] += 1
            for left, right in itertools.combinations(candidates, 2):
                if left[1].dialogue != right[1].dialogue:
                    tally.record(*left, *right, tier, normalize)
    tiers = ("empty", "nonempty")
    return {"exact_repeated_visible_section_keys": len(duplicate_sources),
            "dialogue_records_in_exact_repeated_sections": sum(map(len, duplicate_sources)),
            "distinct_components_with_exact_repeated_sections": len({native[ix[0]].group for ix in duplicate_sources}),
            "exact_cross_dialogue_shared_prefix_keys_by_tier": {tier: shared_prefixes[tier] for tier in tiers},
            "turns_in_repeated_sections_without_complete_valid_prefix": no_complete_prefix,
            **tally.report(tiers)}


def complete_prefix_counts(native, normalize):
    tally = Tally()
    for dialogue in native:
        for first, second in itertools.combinations(dialogue.endpoints, 2):
            tier = "adjacent" if second.position == first.position + 1 else "intervening"
            history = prefix(dialogue, first.position)
            tally.record(dialogue, first, history, dialogue, second, history, tier, normalize)
    return tally.report(("adjacent", "intervening"))


def checked_file(path, expected, limit, *, exact=None):
    require(re.fullmatch(r"[a-f0-9]{64}", expected) is not None, "invalid-sha256-pin")
    require(path.is_absolute() and path.is_file() and path.resolve(strict=True) == path, "canonical-input-file")
    size = path.stat().st_size
    require(0 < size <= limit and (exact is None or size == exact), "bounded-input-file")
    payload = path.read_bytes()
    require(len(payload) == size and sha256(payload).hexdigest() == expected, "input-sha256-mismatch")
    return payload


def checked_stage(stage, filename, digest, expected):
    require(stage.is_absolute() and stage.is_dir() and stage.resolve(strict=True) == stage, "canonical-stage")
    manifest = checked_file(stage / filename, digest, 12_000).decode("ascii").splitlines()
    members = {}
    for line in manifest:
        pin, name = line.split("  ", 1)
        require(name in expected and name not in members, "stage-member-roster")
        members[name] = checked_file(stage / name, pin, 3_000_000)
    require(set(members) == expected, "stage-member-roster")
    return members


def verified_module(name, source, path):
    module = ModuleType(name)
    module.__file__ = str(path)
    # Dataclass annotations can refer to the module namespace at class creation.
    sys.modules[name] = module
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module


def authenticate_ancestors(arguments):
    e515 = checked_stage(arguments.e515_stage, "SHA256SUMS", E515_MANIFEST, E515_FILES)
    e518 = checked_stage(arguments.e518_stage, "E518_STAGE.sha256", E518_MANIFEST, E518_FILES)
    old = verified_module("_quac_preflight_e515", e515["census_e515.py"], arguments.e515_stage / "census_e515.py")
    history = verified_module("_quac_preflight_e518", e518["history_e518.py"], arguments.e518_stage / "history_e518.py")
    capture = json.loads(checked_file(arguments.e515_capture, history.PARENT_CAPTURE, 32_000))
    capacity = json.loads(checked_file(arguments.e515_capacity, history.PARENT_CAPACITY, 64_000))
    previous = json.loads(checked_file(arguments.e518_receipt, E518_RECEIPT, 64_000))
    history.source_binds(capture, capacity, old, sha256(e515["census_e515.py"]).hexdigest())
    require(previous["protocol_sha256"] == E518_PROTOCOL, "e518-protocol-pin")
    require(previous["review_brief_sha256"] == E518_REVIEW and previous["stage_sha256"] == E518_MANIFEST
            and previous["native_source_sha256"] == old.SHA256 and previous["study"] == history.STUDY
            and previous["source_only_owner_census_no_model_scoring"] is True
            and previous["review_packet_or_assessment_released"] is False, "e518-source-lineage")
    return old, history, capacity, previous


def parent_parity(archive, old, history, capacity, previous):
    baseline, policies = history.audit(archive, old)
    require(all(capacity.get(key) == value for key, value in baseline.items()), "e515-replay-parity")
    require(policies == previous["policies"], "e518-replay-parity")


def receipt_base(arguments, old, history):
    return {
        "study": STUDY, "phase": arguments.phase, "protocol_sha256": arguments.protocol_sha256,
        "source_sha256": old.SHA256, "source_role": "publisher_validation", "native_test_opened": False,
        "e515_stage_sha256": E515_MANIFEST, "e515_capture_sha256": history.PARENT_CAPTURE,
        "e515_capacity_sha256": history.PARENT_CAPACITY, "e518_stage_sha256": E518_MANIFEST,
        "e518_receipt_sha256": E518_RECEIPT, "e515_and_e518_exact_replay": True,
        "source_only": True, "model_evaluated": False, "role_or_packet_issued": False,
        "new_token_width_filter_applied": False, "prior_project_overlap_audit_complete": False,
        "semantic_reference_audit_complete": False,
        "provisional_independent_component_floor": PROVISIONAL_GROUP_FLOOR,
    }


def require_repeat_gate(previous, binding):
    fixed = dict(binding, phase="repeat")
    require(set(previous) == set(fixed) | {"counts", "status"}
            and all(previous[key] == value for key, value in fixed.items()), "wrong-repeat-authority")
    count = previous["counts"]["components_with_witness_pair"]
    require(type(count) is int and 0 <= count < PROVISIONAL_GROUP_FLOOR
            and previous["status"] == "repeat-below-provisional-source-floor", "repeat-gate-closed")


def write_safe(output, receipt):
    require(output.is_absolute() and output.parent.is_dir() and output.parent.resolve(strict=True) == output.parent,
            "canonical-output")
    payload = canonical(receipt) + b"\n"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    with os.fdopen(os.open(output, flags, 0o600), "wb") as writer:
        writer.write(payload)
        writer.flush()
        os.fsync(writer.fileno())
    return sha256(payload).hexdigest()


def run(arguments):
    require(arguments.protocol_sha256 == PROTOCOL_SHA256, "wrong-frozen-protocol")
    checked_file(arguments.protocol, arguments.protocol_sha256, 200_000)
    old, history, capacity, previous = authenticate_ancestors(arguments)
    receipt = receipt_base(arguments, old, history)
    replay_control = None
    if arguments.phase == "complete-prefix":
        require(arguments.repeat_receipt is not None, "missing-repeat-authority")
        receipt["repeat_receipt_sha256"] = arguments.repeat_receipt[1]
        replay_control = json.loads(checked_file(Path(arguments.repeat_receipt[0]), arguments.repeat_receipt[1], 64_000))
        require_repeat_gate(replay_control, {key: value for key, value in receipt.items() if key != "repeat_receipt_sha256"})
    else:
        require(arguments.repeat_receipt is None, "unexpected-repeat-authority")
    require(arguments.source.stat().st_mode & 0o077 == 0, "owner-only-source-file")
    archive = json.loads(checked_file(arguments.source, old.SHA256, old.SIZE, exact=old.SIZE))
    parent_parity(archive, old, history, capacity, previous)
    native = dialogues(archive, old)
    actual_repeat = repeat_counts(native, old.normalized)
    if arguments.phase == "repeat":
        receipt["counts"] = actual_repeat
        receipt["status"] = ("repeat-provisional-source-floor-met" if
                             actual_repeat["components_with_witness_pair"] >= PROVISIONAL_GROUP_FLOOR else
                             "repeat-below-provisional-source-floor")
    else:
        require(replay_control["counts"] == actual_repeat, "repeat-count-replay-parity")
        counts = complete_prefix_counts(native, old.normalized)
        receipt["counts"] = counts
        receipt["status"] = ("complete-prefix-provisional-source-floor-met" if
                             counts["components_with_witness_pair"] >= PROVISIONAL_GROUP_FLOOR else
                             "complete-prefix-below-provisional-source-floor")
    return write_safe(arguments.output, receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", required=True, choices=PHASES)
    for name in ("protocol", "e515-stage", "e518-stage", "e515-capture", "e515-capacity", "e518-receipt", "source", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--repeat-receipt", nargs=2, metavar=("FILE", "SHA256"))
    try:
        print(run(parser.parse_args()))
    except (AttributeError, IndexError, KeyError, OSError, TypeError, ValueError) as exc:
        message = str(exc)
        raise SystemExit(message if re.fullmatch(r"quac-preflight-[a-z0-9-]+", message) else
                         "quac-preflight-owner-source-integrity-stop") from None


if __name__ == "__main__":
    main()
