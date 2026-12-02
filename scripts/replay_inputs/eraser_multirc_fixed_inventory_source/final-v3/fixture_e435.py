"""Generated source-role, evidence, leakage and archive tests for E435."""
from copy import deepcopy
import gzip
from io import BytesIO
import json
from pathlib import Path
import tarfile
import tempfile

import qualify_e435 as e


def expect(fn, code):
    try:
        fn()
    except e.Stop as ex:
        assert str(ex) == code, str(ex)
    else:
        raise AssertionError(code)


def records(role, doc, tag, arm, label_base, text, rows, support_a=(0, 2), support_b=(1, 2)):
    for i, target in enumerate((support_a, support_b)):
        references = []
        for s in target:
            original = e.tokens(text.splitlines()[s])
            earlier = sum(len(e.tokens(line)) for line in text.splitlines()[:s])
            references.append({"docid": doc, "start_token": earlier, "end_token": earlier + len(original),
                               "start_sentence": s, "end_sentence": s+1, "text": " ".join(original)})
        identity = f"{arm}{i}"
        for j, label in enumerate(("True", "True", "False")):
            query = f"{tag} {i} || answer {identity} {j}"
            rows.append({"annotation_id": f"{role}{doc}{label_base}{i}{j}", "query": query,
                         "classification": label, "evidences": [references], "docids": [doc], "query_type": None})


def source_fixture():
    bodies = {
        "T0": b"Alfa text\nBeta text\nGamma text\nAlpha text",
        "T1": b"Other source\nBeta source\nGamma source",
        "V0": b"Old long\nMid longer\nEnd short",
        "V1": b"Join Val\nWord with\nDate text",
        "H0": b"Other sentence\nCandidate sentence\nThird sentence",
        "H1": b"JOIN Val\nword With\ndate text",
        "H2 with space": b"Doc first\nDoc second\nDoc last",
    }
    definitions = {
        "train": [("T0", "train unique"), ("T1", "overlap from any option")],
        "val": [("V0", "val unique"), ("V1", "val duplicated document")],
        "test": [("H0", "overlap from any option"), ("H1", "test duplicated document"),
                 ("H2 with space", "test unique")]
    }
    expected, annotation = {}, {}
    for role, layouts in definitions.items():
        rows = []
        for index, (docid, tag) in enumerate(layouts):
            records(role, docid, tag, role, index, bodies[docid].decode(), rows)
        # Cross-role question membership must use every row, even if not all supports qualify.
        if role in ("train", "test"):
            target = "overlap from any option 0"
            for r in rows:
                if r["query"].startswith(target) and r["classification"] == "True":
                    r["evidences"] = []
        expected[role] = len(rows), len(layouts)
        annotation[role] = b"".join(e.encode(x) for x in rows)
    return bodies, annotation, expected


def fixtures_agreement():
    original = "Singing birds\n\n flying birds \nHeavy wind\n"
    d = e.document(original.encode())
    assert d.sentences == ("Singing birds", " flying birds ", "Heavy wind")
    assert d.flat_tokens == ("Singing", "birds", "flying", "birds", "Heavy", "wind")
    assert d.sentence_of_token == (0, 0, 1, 1, 2, 2)
    g = [{"text": ["birds", "flying"], "docid": "D", "start_token": 1, "end_token": 3,
          "start_sentence": 0, "end_sentence": 2}]
    a = e.Option("D", "What can fly?", "Birds", True, [g])
    b = e.Option("D", "What can fly?", "Some animals", True, [g, g])
    c = e.Option("D", "What can fly?", "Wind", False, [])
    q, tag = e.collapse([a, b, c], "D", d)
    assert tag == "clean_exact" and q.wording == a.question
    assert q.support_tokens == {1, 2} and q.support_sentences == {0, 1}
    bad_exact = [dict(g[0], text=["flying", "birds"])]
    d1 = e.Option("D", a.question, "Some animals", True, [bad_exact])
    assert e.collapse([a, d1], "D", d)[1] == "positive-evidence-exact-text"
    bad_sentence = [dict(g[0], end_sentence=3)]
    d2 = e.Option("D", a.question, "Some animals", True, [bad_sentence])
    assert e.collapse([a, d2], "D", d)[1] == "positive-sentence-coordinate-parity"
    alternate = [dict(g[0], start_token=0, end_token=3, text="Singing birds flying")]
    conflict = e.Option("D", a.question, "Some animals", True, [g, alternate])
    assert e.collapse([a, conflict], "D", d)[1] == "different_canonical_evidence_sets"
    assert e.collapse([a, c], "D", d)[1] == "fewer_than_two_positive_options"
    duplicate = e.Option("D", a.question, "Birds", False, [])
    assert e.collapse([a, b, duplicate], "D", d)[1] == "duplicate_or_conflicting_option_form"
    absent = e.Option("D", a.question, "  ", True, [g])
    assert e.collapse([a, b, absent], "D", d)[1] == "blank_original_answer_option"
    opt = e.Option("D", a.question, "Missing", None, [])
    assert e.collapse([a, b, opt], "D", d)[1] == "option_label_absence"
    raw_form = e.Option("D", a.question.swapcase(), "Different raw", True, [g])
    assert e.collapse([a, b, raw_form], "D", d)[1] == "raw_question_forms_disagree"
    # Subset pairs do not satisfy strict opposite-exclusive geometry.
    assert e.one_twin([q, e.Query("subset", frozenset({1}), frozenset({2}))]) is None


def archive(docs, split, extra=None):
    data = BytesIO()
    with tarfile.open(fileobj=data, mode="w") as tar:
        for folder in ("multirc", "multirc/docs"):
            info = tarfile.TarInfo(folder)
            info.type = tarfile.DIRTYPE
            tar.addfile(info)
        for name, raw in {**{f"multirc/docs/{d}": v for d, v in docs.items()},
                          **{f"multirc/{role}.jsonl": r for role,r in split.items()},
                          "multirc/.gitignore": b"synthetic archive metadata\n"}.items():
            info = tarfile.TarInfo(name)
            info.size = len(raw)
            tar.addfile(info, BytesIO(raw))
        if extra is not None:
            info = tarfile.TarInfo(extra[0])
            info.type = extra[1]
            tar.addfile(info)
    return gzip.compress(data.getvalue(), mtime=0)


def main():
    docs, annotations, expected = source_fixture()
    fixture = archive(docs, annotations)
    decoded, split, meta = e.regular_archive(fixture)
    assert decoded == docs and split == annotations and meta["document_files"] == 7 and meta["metadata_files"] == 1
    got = e.qualify(decoded, split, expected)
    count = got["pure_role_pair_counts_after_component_filter"]
    assert count["test"]["document_components"] == count["val"]["document_components"] == 1
    assert got["exploratory_publisher_val_and_test_pooled"]["document_components"] == 3
    assert got["exploratory_publisher_val_and_test_pooled"]["roles"] == {"test": 2, "val": 1}
    assert got["exact_source_connected_components_by_role_set"] == {
        "test": 1, "test+val": 1, "test+train": 1, "train": 1, "val": 1}
    assert got["cross_role_witness_counts_by_binding"] == {"normalized": 1, "question": 2}
    assert not any(got["decisions"].values())
    assert count["test"]["capacity_and_duplicate_counts"]["shared_union_fits_at_3"] == 1
    assert sum(x["all_component_count"] for x in got["fit_and_tuning_from_pure_train_only"].values()
               if "all_component_count" in x) == 1
    shuffled = {k: b"".join(line + b"\n" for line in v.splitlines()[::-1]) for k, v in annotations.items()}
    assert e.qualify(docs, shuffled, expected) == got
    assert e.qualify(dict(reversed(docs.items())), annotations, expected) == got
    expect(lambda: e.regular_archive(archive(docs, annotations, ("multirc/docs/H0", tarfile.REGTYPE))),
           "archive-duplicate-or-unsafe-name")
    expect(lambda: e.regular_archive(archive(docs, annotations, ("multirc/docs/link", tarfile.SYMTYPE))),
           "archive-regular-files-only")
    expect(lambda: e.regular_archive(archive(docs, annotations, ("multirc/../escape", tarfile.REGTYPE))),
           "archive-member-path")
    expect(lambda: e.strict_json(b'{"x":1,"x":2}'), "duplicate-json-field")
    first = e.strict_json(annotations["test"].splitlines()[0])
    broken = deepcopy(first)
    broken["query"] += " || extra identity"
    expect(lambda: e.parse_options(e.encode(broken), 1, {k:e.document(v) for k,v in docs.items()}),
           "annotation-option-envelope")
    with tempfile.TemporaryDirectory(prefix="e435-generated-") as tmp:
        path = Path(tmp).resolve() / "output.safe.json"
        d = e.write(path, got)
        assert d == e.digest(path.read_bytes())
        assert e.read(path, d, 64*1024, private=True) == path.read_bytes()
        expect(lambda: e.read(path, "0"*64, 64*1024), "input-sha256-or-size")
    assert not e.allowed_doc_key(" leading") and not e.allowed_doc_key("trailing ")
    expect(lambda: e.regular_archive(archive(docs, annotations, ("multirc/.unapproved", tarfile.REGTYPE))),
           "archive-unknown-content-role")
    fixtures_agreement()
    print(e.encode({"study": e.STUDY, "generated_only": True, "no_native_payload_opened": True,
                    "same_exact_token_positions_and_both_positive_option_records": True,
                    "candidate_sentence_and_token_coordinate_parity": True,
                    "disagreeing_source_spans_and_missing_options_fail_closed": True,
                    "negative_and_unusable_questions_still_link_source_components": True,
                    "fit_tune_and_pooled_held_are_distinct_from_pure_test": True,
                    "path_link_duplicate_digest_guards": True,
                    "interior_space_and_exact_gitignore_header_amendment": True,
                    "blank_train_option_counts_but_blocks_whole_query": True, "synthetic_census": got}).decode().strip())


if __name__ == "__main__":
    main()
