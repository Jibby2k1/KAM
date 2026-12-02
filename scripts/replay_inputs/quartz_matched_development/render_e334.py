"""Freeze the reviewed owner-local QuaRTz reader role using the exact E334 prompts."""
from argparse import ArgumentParser
from importlib.metadata import version
from pathlib import Path
import re
from unicodedata import normalize

from common_e334 import (
    BATCH, CANDIDATES, CONDITIONS, CONTEXT, LAYOUTS, PROTOCOL_PIN, ROWS, SOURCE_AUTHORITY,
    STUDY, TOKENIZER_FILES, assert_tokens, authenticate_protocol, canonical, decode, file_sha,
    ishash, keys, lengths_index, need, private_read, sha, validate_receipt, validate_wire,
    verify_tokenizer, width_census, write_owner,
)


AUTHORIZATION = "owner-local-e334-render-only"
INSTRUCTION = "Choose one option and reply with the single letter A or B."
STUDY_SOURCE = "kam-e325-quartz-source-only-v1"
ORDER_EXPECTED = {
    "study": STUDY, "revision": SOURCE_AUTHORITY["revision"], "validation_rows": ROWS,
    "validation_reader_sha256": SOURCE_AUTHORITY["validation_reader_sha256"],
    "validation_ancestry_sha256": "ad3cef07b0c87366ee1b1bd4632f7434bf269d9cb061da254c04b95726af864e",
    "train_ancestry_sha256": "0f739e319ee25588c4191f55dc1435c9309e966a291d722f9fd8359cac2bf727",
    "native_author_order_sha256": SOURCE_AUTHORITY["native_author_order_sha256"],
    "publisher_groups": 41, "publisher_groups_max_size": 10,
    "full_exact_parent_digest": "f9960003c1657b6aedc9788b1e3b600c96d944c39d594b495f95d040abaf842c",
    "independent_paths_exactly_agree": True, "labels_read": 0,
}


def native_text(value):
    """Match E325 registered_text without changing any source bytes."""
    return (type(value) is str and 0 < len(value.encode("utf-8")) <= 16384
            and bool(value.strip()) and "\x00" not in value)


def option_identity(text):
    return tuple(re.findall(r"[^\W_]+", normalize("NFKC", text).casefold()))


def validate_source_rows(rows, count=ROWS):
    need(type(rows) is list and len(rows) == count, "sealed_E338_projection_row_count_differs")
    for ordinal, row in enumerate(rows):
        need(keys(row, ("ordinal", "evidence", "question", "choices"))
             and type(row["ordinal"]) is int and row["ordinal"] == ordinal
             and native_text(row["evidence"]) and native_text(row["question"]),
             "sealed_E338_projection_order_or_schema_differs")
        choices = row["choices"]
        need(type(choices) is list and len(choices) == 2 and all(native_text(v) for v in choices),
             "sealed_E338_native_choice_scope_differs")
        identities = [option_identity(choice) for choice in choices]
        need(all(identities) and identities[0] != identities[1], "native_option_normalized_collision")
    return rows


def render(row, cond, layout):
    need(cond in CONDITIONS and layout in LAYOUTS, "unknown_rendering_coordinates")
    first, second = row["choices"] if layout == "native" else row["choices"][::-1]
    text = INSTRUCTION + "\n\n"
    if cond in ("full", "rule-only"):
        text += "Rule:\n" + row["evidence"] + "\n\n"
    if cond in ("full", "question-only"):
        text += "Question:\n" + row["question"] + "\n\n"
    return text + "A. " + first + "\nB. " + second + "\n\nAnswer:"


def reconstruct(row, cond, layout):
    # Independently assemble all five literal blocks and select the indexed subset.
    indices = {"full": (1, 2), "question-only": (2,), "rule-only": (1,), "options-only": ()}
    permutation = (1, 0) if layout == "mirror" else (0, 1)
    blocks = (
        "Choose one option and reply with the single letter A or B.",
        f'Rule:\n{row["evidence"]}',
        f'Question:\n{row["question"]}',
        "A. {0}\nB. {1}".format(*(row["choices"][index] for index in permutation)),
        "Answer:",
    )
    for index in range(2):
        need(permutation[permutation[index]] == index, "mirror_is_not_an_involution")
    return "\n\n".join(blocks[index] for index in (0, *indices[cond], 3, 4))


def tokenize_view(text, tokenizer, candidates=None):
    def exact_decode(ids):
        return tokenizer.decode(ids, clean_up_tokenization_spaces=False, skip_special_tokens=False)

    def encode(x):
        return tokenizer.encode(x, add_special_tokens=False)

    special, vocab = set(tokenizer.all_special_ids), len(tokenizer)
    tokens = encode(text)
    assert_tokens(tokens, vocab, special)
    need(exact_decode(tokens) == text, "prompt_token_roundtrip_differs")
    ids = []
    for suffix in CANDIDATES:
        combined = encode(text + suffix)
        need(type(combined) is list and len(combined) == len(tokens) + 1
             and combined[:-1] == tokens, "letter_is_not_one_prefix_stable_token")
        appended = combined[-1]
        need(type(appended) is int and 0 <= appended < vocab and appended not in special
             and exact_decode([appended]) == suffix and exact_decode(combined) == text + suffix,
             "letter_suffix_identity_changed")
        ids.append(appended)
    need(ids[0] != ids[1] and (candidates is None or ids == candidates),
         "letter_registry_not_distinct_or_invariant")
    return tokens, ids


def compile_wire(rows, tokenizer, count=ROWS):
    validate_source_rows(rows, count)
    wire, commitments = [], []
    candidates = None
    for row in rows:
        for condition in CONDITIONS:
            for layout in LAYOUTS:
                text = render(row, condition, layout)
                need(text.encode("utf-8") == reconstruct(row, condition, layout).encode("utf-8"),
                     "independent_prompt_reconstruction_disagrees")
                tokens, candidates = tokenize_view(text, tokenizer, candidates)
                key = {"ordinal": row["ordinal"], "condition": condition, "layout": layout}
                wire.append({**key, "tokens": tokens})
                commitments.append({**key, "prompt_utf8_sha256": sha(text.encode("utf-8"))})
    need(candidates is not None, "empty_reader_projection")
    return wire, candidates, sha(canonical(commitments))


def decode_reader_jsonl(raw):
    need(raw.endswith(b"\n") and b"\r\n" not in raw, "noncanonical_E338_reader_wire_framing")
    return [decode(line) for line in raw[:-1].split(b"\n")]


def receipt_from(wire, candidates, render_pin, count=ROWS):
    receipt = {
        "study": STUDY, "protocol_sha256": PROTOCOL_PIN, "source": SOURCE_AUTHORITY,
        "rows": count, "views": len(wire), "conditions": list(CONDITIONS), "layouts": list(LAYOUTS),
        "candidate_token_ids": candidates, "tokenizer_files": TOKENIZER_FILES,
        "reviewed_rendering_sha256": render_pin, "blind_wire_sha256": sha(canonical(wire)),
        "width_census": width_census(lengths_index(wire)),
    }
    return validate_receipt(receipt, count)


def reviewed_custody(args):
    pins = SOURCE_AUTHORITY
    need(file_sha(args.source_stage / "E325_STAGE.sha256") == pins["stage_manifest_sha256"]
         and args.order_review_sha256 == pins["independent_source_order_review_sha256"],
         "source_stage_or_reviewed_order_commitment_changed")
    read = lambda path, pin: decode(private_read(path, 2 * 1024 * 1024, pin))
    acquisition = read(args.acquisition, pins["acquisition_receipt_sha256"])
    materialized = read(args.materialization, pins["materialization_receipt_sha256"])
    audit = read(args.source_audit, pins["source_audit_sha256"])
    review = read(args.order_review, pins["independent_source_order_review_sha256"])
    need(all(row["study"] == STUDY_SOURCE and row["revision"] == pins["revision"]
             and row["stage_manifest_sha256"] == pins["stage_manifest_sha256"]
             for row in (acquisition, materialized, audit)), "source_authority_or_scope_changed")
    need(acquisition["status"] == "two_named_objects_acquired" and acquisition["rows_read"] == 0
         and all(
             [{key: row[key] for key in ("role", "sha256")} for row in view] == pins["source_objects"]
             for view in (acquisition["objects"], materialized["source_objects"])
         ), "source_objects_or_acquisition_changed")
    need(materialized["acquisition_receipt_sha256"] == pins["acquisition_receipt_sha256"]
         and materialized["ordinary_development_label_blind_source_qualified"] is True
         and materialized["ordinary_development_row_denominator"] == ROWS
         and materialized["official_answer_key_column_value_reads"] == 0
         and materialized["publisher_training_choice_value_reads"] == 0
         and materialized["publisher_test_objects_opened"] == 0,
         "label_blind_materialization_scope_changed")
    materialized_map = {row["role"]: row for row in materialized["materialized_private_roles"]}
    need(materialized_map["validation_reader"]["sha256"] == pins["validation_reader_sha256"]
         and materialized_map["validation_reader"]["rows"] == ROWS
         and materialized_map["validation_ancestry"]["sha256"] == ORDER_EXPECTED["validation_ancestry_sha256"]
         and materialized_map["train_ancestry"]["sha256"] == ORDER_EXPECTED["train_ancestry_sha256"],
         "label_free_materialized_order_scope_changed")
    need(audit["materialization_receipt_sha256"] == pins["materialization_receipt_sha256"]
         and audit["label_value_reads"] == 0 and audit["independent_paths_exactly_agree"] is True
         and audit["publisher_training_exclusion_rows"] == 2696
         and audit["publisher_development_rows"] == ROWS
         and audit["decisions"]["ordinary_development_label_blind_source_qualified"] is True
         and audit["decisions"]["ordinary_development_row_denominator"] == ROWS,
         "ordinary_qualified_source_decision_changed")
    need(review == ORDER_EXPECTED, "independent_author_order_or_custody_review_changed")


def owner_render(args):
    authenticate_protocol()
    need(args.authorization == AUTHORIZATION, "source_read_not_authorized")
    reviewed_custody(args)
    verified_tok = TOKENIZER_FILES
    verify_tokenizer(args.tokenizer, verified_tok)
    need(version("tokenizers") == "0.22.2" and version("transformers") == "5.14.0",
         "registered_tokenizer_runtime_differs")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    raw = private_read(args.reader, 32 * 1024 * 1024, SOURCE_AUTHORITY["validation_reader_sha256"])
    inputs = decode_reader_jsonl(raw)
    wire, candidate_ids, render_pin = compile_wire(inputs, tokenizer)
    receipt = receipt_from(wire, candidate_ids, render_pin)
    validate_wire(wire, receipt, len(tokenizer), set(tokenizer.all_special_ids))
    args.output.mkdir(mode=0o700)
    need(write_owner(args.output / "blind-wire.json", wire) == receipt["blind_wire_sha256"], "blind_wire_seal_differs")
    print(write_owner(args.output / "reader-receipt.json", receipt))


def main():
    parser = ArgumentParser(description=__doc__)
    for option in ("source-stage", "acquisition", "materialization", "source-audit", "order-review",
                   "reader", "tokenizer", "output"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--order-review-sha256", required=True)
    parser.add_argument("--authorization", required=True)
    try:
        owner_render(parser.parse_args())
    except (ValueError, OSError, TypeError, KeyError, AttributeError, RuntimeError):
        raise SystemExit("E334_owner_renderer_stopped") from None


if __name__ == "__main__":
    main()
