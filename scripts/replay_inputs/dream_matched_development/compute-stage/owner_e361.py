"""Owner-only DREAM ordinary key join and separate gold-free E359 six-view role sealing."""
from argparse import ArgumentParser
from importlib.metadata import version
import os
from pathlib import Path

from audit_e361 import arguments, replay_seal
from common_e361 import (CHECKPOINTS, COMPUTE_PIN, FINAL_E359, LETTER_MODES, PROSPECT_SHA, QUESTIONS, SOURCE_PIN,
                          STUDY, digest, encode, inherit, private_dir, read_doc, require, source_receipt)
from metrics_e361 import aligned_letter_scores, fuse, groups_to_ids, ordinary_reduce
from project_e361 import DIALOGUES, SERVING, Stop, blind_records, read_exact_body, read_json, seal, split_roles
from render_e361 import build


ORDINARY_AUTH = "authorized-owner-E361-gold-after-seven-ordinary-prediction-seals"
ROLE_AUTH = "authorized-owner-E361-gold-free-E359-six-view-role-seals"
ROLE_NAMES = ("slope_fit", "calibration", "assessment")


def source_prompts(path, src):
    private_dir(path)
    parent = path / "owner-private"
    private_dir(parent)
    require({p.name for p in parent.iterdir()} ==
            {"blind-prompts.owner.json", "grouping.owner.json", "parity-roles.owner.json"},
            "DREAM-source-owner-package-roster-changed")
    prompts, _ = read_doc(parent / "blind-prompts.owner.json", 8 << 20, src["blind_prompt_sha256"])
    groups, _ = read_doc(parent / "grouping.owner.json", 1 << 20, src["owner_grouping_sha256"])
    roles, _ = read_doc(parent / "parity-roles.owner.json", 1 << 20, src["owner_parity_roles_sha256"])
    require(type(groups) is dict and set(groups) == {"primary", "bare_stem"}, "DREAM-source-group-roster-changed")
    groups_to_ids(groups["primary"], QUESTIONS)
    groups_to_ids(groups["bare_stem"], QUESTIONS)
    return prompts, groups, roles


def numeric_source_check(args, prompts, safe):
    _, _, base = inherit(args)
    base.verify_tokenizer(args.tokenizer)
    require(version("tokenizers") == "0.22.2" and version("transformers") == "5.14.0",
            "DREAM-owner-tokenizer-version-differs")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    raw, receipt = build(prompts, tokenizer, base.TOKENIZER_FILES, args.phase)
    require(digest(raw) == safe["blind_wire_sha256"] and
            digest(encode(receipt)) == safe["reader_receipt_sha256"], "DREAM-owner-blind-token-replay-changed")


def author_labels(raw, source, prompts, groups, roles, dialogues=DIALOGUES, count=QUESTIONS):
    require(digest(raw) == source["source_sha256"], "DREAM-owner-exact-author-member-changed")
    native = read_json(raw)
    verified, primary, alternate, counts = blind_records(native, dialogues, count)
    require(verified == prompts and {"primary": primary, "bare_stem": alternate} == groups and
            counts == source["group_counts"] and split_roles(primary, alternate) == roles,
            "DREAM-owner-original-order-or-component-replay-changed")
    labels = []
    for _, questions, _ in native:
        for question in questions:
            answer = question["answer"]
            matches = [position for position, option in enumerate(question["choice"]) if answer == option]
            require(len(matches) == 1, "DREAM-author-answer-missing-or-ambiguous-exact-choice")
            labels.append(matches[0])
    require(len(labels) == count, "DREAM-author-key-denominator-changed")
    return labels


def matched_ordinary(args, rune=replay_seal, opened=read_exact_body, numeric=numeric_source_check):
    require(args.phase == "ordinary" and args.authorization == ORDINARY_AUTH,
            "ordinary-gold-join-needs-separate-owner-authorization")
    safe, scores, wire = rune(args)
    # Production branch has independently revalidated every output before touching the source object.
    require(safe["phase"] == "ordinary" and safe["native_rows"] == QUESTIONS and
            safe["gold_accessed"] is False and len(safe["readers"]) == 7, "DREAM-owner-key-release-incomplete")
    src = source_receipt(args.source)
    prompts, groups, roles = source_prompts(args.source, src)
    numeric(args, prompts, safe)
    require(all(row["chars"] == len(prompts[row["ordinal"]]["options"][row["solution"]]) for row in wire),
            "DREAM-owner-option-original-character-extent-changed")
    private_object = opened(args.author_blob)
    labels = author_labels(private_object, src, prompts, groups, roles)
    metrics = ordinary_reduce(scores, labels, groups["primary"], groups["bare_stem"])
    return {"study": STUDY, "status": "complete-author-DREAM-development-ordinary",
            "protocol_sha256": PROSPECT_SHA, "computational_protocol_sha256": COMPUTE_PIN,
            "source_receipt_sha256": SOURCE_PIN, "seven_reader_qualification_sha256": args.qualification_sha256,
            "native_questions": QUESTIONS, "author_choices_derived_inside_owner_only": len(labels),
            "all_frozen_reader_receipts": safe["readers"], "metrics": metrics,
            "author_test_train_or_annotation_accessed": False,
            "E359_role_scores_opened": False, "raw_rows_keys_scores_or_groups_exported": False}


def role_reference_payloads(rows, primary, roles, native=QUESTIONS, min_assessment=300):
    groups_to_ids(primary, native)
    require(roles["status"] == "fixed_eligible_blind_role_roster" and set(roles["roles"]) == set(ROLE_NAMES) and
            set(roles["role_counts"]) == set(ROLE_NAMES) and roles["role_counts"]["assessment"] >= min_assessment,
            "DREAM-E359-role-release-is-closed")
    flattened = [tuple(g) for role in ROLE_NAMES for g in roles["roles"][role]]
    require(sorted(flattened) == sorted(tuple(g) for g in primary) and
            all(len(roles["roles"][name]) == roles["role_counts"][name] for name in ROLE_NAMES),
            "DREAM-E359-group-roles-overlap-or-omit-native-rows")
    require(type(rows) is list and len(rows) == len(CHECKPOINTS) == 7, "DREAM-E359-seven-references-required")
    model_refs = [aligned_letter_scores(r, native) for r in rows]
    output = {}
    for role in ROLE_NAMES:
        components = roles["roles"][role]
        ordinals = sorted(i for component in components for i in component)
        packed = []
        for ordinal in ordinals:
            models = []
            for key, all_scores in zip(CHECKPOINTS, model_refs, strict=True):
                aligned = all_scores[ordinal]
                average = fuse(aligned, LETTER_MODES)
                models.append({"model_key": key, "aligned_by_layout": [aligned[mode] for mode in LETTER_MODES],
                               "exact_six_score_average": average,
                               "exact_six_winner": max(range(3), key=average.__getitem__)})
            packed.append({"ordinal": ordinal, "models": models})
        output[role] = {"role": role, "component_ordinals": components, "rows": packed}
    require(sum(len(data["rows"]) for data in output.values()) == native, "DREAM-letter-reference-denominator-lost")
    return output


def matched_reference(args, rune=replay_seal, numeric=numeric_source_check):
    require(args.phase == "letters" and args.authorization == ROLE_AUTH,
            "six-view-reference-needs-separate-gold-free-owner-authorization")
    safe, scores, _ = rune(args)
    require(safe["phase"] == "letters" and safe["native_rows"] == QUESTIONS and
            safe["gold_accessed"] is False and len(safe["readers"]) == 7, "DREAM-letter-reference-package-incomplete")
    src = source_receipt(args.source)
    prompts, groups, roles = source_prompts(args.source, src)
    numeric(args, prompts, safe)
    require(roles == split_roles(groups["primary"], groups["bare_stem"]), "DREAM-E359-role-split-rerun-differs")
    references = role_reference_payloads(scores, groups["primary"], roles)
    args.output.mkdir(mode=0o700)
    stamps = {}
    for name, data in references.items():
        folder = args.output / name
        folder.mkdir(mode=0o700)
        keyless = {"study": SERVING, "E359_final_protocol_sha256": FINAL_E359,
                   "letters_qualification_sha256": args.qualification_sha256,
                   "owner_parity_roles_sha256": src["owner_parity_roles_sha256"],
                   "layout_order": list(LETTER_MODES), "gold_accessed": False, **data}
        stamps[name] = {
            "private_reference_sha256": seal(folder / "complete-six-view.owner.json", encode(keyless)),
            "components": len(data["component_ordinals"]), "questions": len(data["rows"]),
        }
    return {"study": SERVING, "status": "separate-owner-role-references-sealed-no-policy-assessment",
            "protocol_sha256": PROSPECT_SHA, "computational_protocol_sha256": COMPUTE_PIN,
            "E359_final_protocol_sha256": FINAL_E359, "source_receipt_sha256": SOURCE_PIN,
            "letters_qualification_sha256": args.qualification_sha256, "reader_count": 7,
            "native_questions": QUESTIONS, "reference_roles": stamps, "no_author_key_access": True,
            "assessment_actions_yet_evaluated": False, "raw_reference_scores_or_component_rows_exported": False}


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    arguments(cli)
    for field in ("source", "tokenizer", "qualification", "output"):
        cli.add_argument("--" + field, type=Path, required=True)
    cli.add_argument("--qualification-sha256", required=True)
    cli.add_argument("--authorization", required=True)
    cli.add_argument("--author-blob", type=Path)
    args = cli.parse_args()
    os.umask(0o077)
    try:
        if args.phase == "ordinary":
            require(args.author_blob is not None, "ordinary-owner-exact-author-blob-required")
            report = matched_ordinary(args)
            print(seal(args.output, encode(report)))
        else:
            require(args.author_blob is None, "gold-bearing-object-outside-E359-reference-stage")
            report = matched_reference(args)
            print(seal(args.output / "roles.safe.json", encode(report)))
    except (Stop, ValueError, OSError, RuntimeError, KeyError, TypeError):
        raise SystemExit("E361 owner action stopped at a source, qualification or phase boundary.") from None
