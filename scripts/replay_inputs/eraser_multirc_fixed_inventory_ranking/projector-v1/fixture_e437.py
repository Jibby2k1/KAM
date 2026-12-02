"""Generated E437 exact role rejoin and independently verified E419 token ABI."""
from argparse import ArgumentParser, Namespace
import ast
import json
from pathlib import Path
import stat
import tempfile
from unittest.mock import patch

import numpy as np

import handoff_e437 as e


def records():
    docs, annotation, known = {}, {}, {}
    per_role = {"train": 18, "val": 2, "test": 3}
    for role in e.parent.ROLES:
        lines = []
        for j in range(per_role[role]):
            doc = f"{role}{j}"
            sentences = (f"Antecedent {doc}", f"Second source {doc}", "Echo repeat", "Echo repeat")
            docs[doc] = ("\n".join(sentences) + "\n").encode()
            for query_idx, source in enumerate((0, 1)):
                q = f"Exact question {doc} {query_idx}?"
                word = e.parent.tokens(sentences[source])
                start = sum(len(e.parent.tokens(s)) for s in sentences[:source])
                support = [{"text":" ".join(word), "docid":doc, "start_token":start, "end_token":start+len(word),
                            "start_sentence":source, "end_sentence":source+1}]
                for x, label in enumerate(("True", "True", "False")):
                    lines.append({"annotation_id":f"{q} {x}", "query":f"{q} || synthetic SECRET option {x}",
                                  "classification":label, "evidences":[support], "docids":[doc]})
        annotation[role] = b"".join(map(e.encode, lines))
        known[role] = len(lines), per_role[role]
    return docs, annotation, known


def token_reference(t, neutral, arrays):
    def fetch(which, idx):
        off, raw = arrays[f"{which}_sequence_indptr"], arrays[f"{which}_tokens"]
        return raw[off[idx]:off[idx+1]].tolist()
    q = 0
    for doc in neutral["documents"]:
        for expected_query in doc["questions"]:
            start, end = arrays["candidate_indptr"][q:q + 2]
            ours = arrays["candidate_reference"][start:end]
            assert [fetch("candidate", i) for i in ours] == [
                t.encode("passage: " + sentence).ids for sentence in doc["sentences"]]
            assert fetch("query", arrays["query_reference"][q]) == t.encode("query: " + expected_query).ids
            assert ours[-1] == ours[-2]  # Same texts yet two stable ordinal appearances.
            q += 1


def original_e419_reference():
    # Use exactly the original tokenizer+NPZ reader functions, without importing encoder/model code.
    original = e.parent.read(e.HERE / "e419/embed_finqa_e5.py", e.ENCODER_SOURCE, 128 * 1024)
    ast_source = ast.parse(original.decode())
    ast_source.body = [statement for statement in ast_source.body
                       if isinstance(statement, ast.FunctionDef)
                       and statement.name in ("read_sequences", "read_role")]
    assert len(ast_source.body) == 2
    frame = {"np": np, "json": json, "LOCK": json.loads(e.parent.read(
                 e.HERE / "e419/E5_LOCK.json", e.E5_LOCK, 16 * 1024)),
             "LONG_POLICY": e.E5_POLICY,
             "require": e.need, "digest": lambda x: e.digest(x.read_bytes())}
    exec(compile(ast_source, "<unchanged E419 ABI>", "exec"), frame)
    return frame["read_role"]

def main():
    p = ArgumentParser()
    p.add_argument("--tokenizer", required=True, type=Path)
    args = p.parse_args()
    t = e.tokenizer(args.tokenizer)
    raw, ann, sizes = records()
    c = e.parent.qualify(raw, ann, sizes)
    fixture_scopes = {role: (c["fit_and_tuning_from_pure_train_only"][role]["components_with_any_clean_query"],
                             c["fit_and_tuning_from_pure_train_only"][role]["clean_query_count"])
                      for role in ("fit","tuning")}
    fixture_scopes |= {"official-development": (2, 4), "official-test": (3, 6)}
    roster = e.select_roles(raw, ann, c, sizes, fixture_scopes)
    nonce = b"Q"*32
    files, shapes, pins = e.role_products(roster, nonce)
    assert set(shapes) == set(e.SCOPES)
    numbers = {}
    for role in e.SCOPES:
        js = f"blind-roles/{role}/reader.private.json"
        body = e.parent.strict_json(files[js])
        assert "SECRET" not in files[js].decode()
        assert len(body["documents"]) == shapes[role]["documents"]
        labels = [e.parent.strict_json(x) for x in files[f"support-roles/{role}/role-labels.private.jsonl"].splitlines()]
        assert all(set(val) == {"ordinal", "component", "support_ordinals"} for val in labels)
        assert [val["ordinal"] for val in labels] == list(range(shapes[role]["questions"]))
        arrays, note = e.token_arrays(t, body, role, shapes[role])
        token_reference(t, body, arrays)
        if role in e.HELD:
            d = e.parent.strict_json(files[f"twin-roles/{role}/role-twins.private.json"])
            for index, twin in enumerate(d["twins"]):
                assert twin["question_ordinals"] == [2*index, 2*index+1]
                assert labels[2*index]["component"] == labels[2*index+1]["component"] == twin["component"]
                a, b, c = arrays["candidate_indptr"][2*index:2*index+3]
                assert (arrays["candidate_reference"][a:b] == arrays["candidate_reference"][b:c]).all()
                assert labels[2*index]["support_ordinals"] != labels[2*index+1]["support_ordinals"]
        assert note["no_truncation"] and not note["gold_or_model_scores_opened"]
        numbers[role] = {"docs": len(body["documents"]), "queries": note["questions"],
                         "occurrences": note["candidate_instances"], "twin_keys": shapes[role]["twins"]}
        bad_carrier = body | {"ground_truth": [0]}
        try:
            e.token_arrays(t, bad_carrier, role, shapes[role])
        except ValueError as exc:
            assert str(exc) == "held-label-free-neutral-envelope"
        else:
            raise AssertionError("gold accepted to blind numeric conversion")
    assert len({s["blind_sha256"] for s in shapes.values()}) == 4
    other_files, _, _ = e.role_products(roster, b"R"*32)
    assert files["blind-roles/official-test/reader.private.json"] != other_files["blind-roles/official-test/reader.private.json"]
    check_e419 = original_e419_reference()
    prefix = {k: tuple(t.encode(k+": ", add_special_tokens=False).ids) for k in ("query", "passage")}
    with tempfile.TemporaryDirectory(prefix="e437-generated-") as tmp:
        root = Path(tmp).resolve()
        role = "official-test"
        handoff_file = {"study": e.STUDY, "stage_sha256": "a"*64, "source_census_sha256": e.CENSUS,
                        "protocol_sha256": e.PROTOCOL, "held_roles_merged": False, "roles": shapes}
        source = root/"source"
        e.write_tree(source,files | {"handoff.safe.json":e.encode(handoff_file)})
        for role in e.SCOPES:
            blind = source/f"blind-roles/{role}/reader.private.json"
            adjusted = Namespace(handoff=source/"handoff.safe.json", handoff_sha256=e.digest(e.encode(handoff_file)),
                                 stage_sha256="a"*64, blind=blind, role=role, tokenizer=args.tokenizer,
                                 output=root/f"tokens-{role}")
            with patch.dict(e.SCOPES, fixture_scopes):
                pins_ = e.tokenize(adjusted)
            token_receipt = adjusted.output/"token-receipt.safe.json"
            assert pins_ == e.digest(token_receipt.read_bytes())
            assert stat.S_IMODE(adjusted.output.stat().st_mode) == 0o700
            assert {p.name for p in adjusted.output.iterdir()} == {"tokens.private.npz", "token-receipt.safe.json"}
            seq_q, seq_k, verified = check_e419(
                token_receipt, pins_, adjusted.output / "tokens.private.npz", prefix)
            assert len(seq_q) == verified["unique_query_tokens"] and len(seq_k) == verified["unique_passage_tokens"]
            with np.load(adjusted.output/"tokens.private.npz",allow_pickle=False) as npz:
                assert set(npz.files) == {"query_sequence_indptr","query_tokens","query_reference",
                    "candidate_sequence_indptr","candidate_tokens","candidate_reference","candidate_kind","candidate_indptr"}
    print(e.encode({"study": e.STUDY, "generated_only": True, "no_native_corpus_or_models": True,
                    "no_held_label_or_question_option_field_in_encoder_wire": True,
                    "distinct_owner_private_roles_and_no_raw_ids": True,
                    "inference_exact_reference_and_all_original_candidate_occurrences": True,
                    "actual_pinned_e419_tokenizer_sha256": e.E5_TOKENIZER,
                    "unchanged_original_e419_reader_accepted_all_four_generated_roles": True, "roles": numbers}).decode().strip())


if __name__ == "__main__":
    main()
