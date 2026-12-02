"""Generated-only source qualification smoke for the V3-bound test stage."""
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import hmac
from pathlib import Path
from subprocess import run
import sys
from tempfile import TemporaryDirectory

from projector import (EXPECTED, held_release, read_role, read_v3_dev_roster, test_member,
                       verify_existing, writer)
from scope import (FORMATS, HYPOTHESES, PROTOCOL, STUDY, V3_AGGREGATE_PIN, V3_STUDY,
                   V3_VERIFIER_PIN, canonical_held_plan, digest, documented, exclusive_write,
                   json_bytes, parse_json, verify_dev_envelope)

NO_EXTERNAL = {"status": "unavailable", "scope": "generated fixture", "accessions": []}
NONCE = bytes(range(32))


def expect_stop(fn, code):
    try:
        fn()
    except ValueError as e:
        assert code in str(e), str(e)
        return
    raise AssertionError(code)


def word(i):
    return "".join(chr(97 + i//26**j % 26) for j in range(5))


def make_source(role, start):
    idx = start
    docs = []
    for typ, amount in zip(FORMATS, EXPECTED[role], strict=True):
        for _ in range(amount):
            seed = word(idx)
            parts = ["café " + " ".join(f"{section}{seed}{word(j)}" for j in range(8))
                     for section in ("first", "second", "third")] + [" \t\u00a0"]
            text, offsets, pos = "\n".join(parts), [], 0
            for part in parts:
                offsets.append([pos, pos+len(part)])
                pos += len(part)+1
            annotations = {h: {"choice": "NotMentioned", "spans": []} for h in HYPOTHESES}
            left, right = 2*(idx%8), 2*(idx%8)+1
            annotations[HYPOTHESES[left]] = {"choice": "Entailment", "spans": [0, 2]}
            annotations[HYPOTHESES[right]] = {"choice": "Entailment", "spans": [1, 2]}
            docs.append({"id": idx, "url": "https://source.example/" + seed, "file_name": "generated",
                         "document_type": typ, "text": text, "spans": offsets,
                         "annotation_sets": [{"annotations": annotations}]})
            idx += 1
    labels = {h: {"hypothesis": f"Generated claim {i}."} for i,h in enumerate(HYPOTHESES)}
    return {"documents": docs, "labels": labels}


def exact_authority_boundary():
    root = Path(__file__).resolve().parent
    prior = root/"parent_v3_safe"
    agg, verify = prior/"v3-dev-aggregate.safe.json", prior/"v3-dev-verifier.safe.json"
    assert digest(agg.read_bytes()) == V3_AGGREGATE_PIN
    assert verify_dev_envelope(agg, verify, V3_VERIFIER_PIN)[1]["rows"] == 24
    expect_stop(lambda: verify_dev_envelope(agg, verify, "f"*64), "exact_v3_verifier_pin_required")
    plan = canonical_held_plan()
    assert plan["first_byte"] == 7683 and plan["last_byte"] == 509145
    assert plan["range_bytes"] == 501_463 and plan["last_byte"] - plan["first_byte"] + 1 == 501_463
    assert plan["decoded_bytes"] == 2_260_203 and plan["parent_v3_dev_verifier_sha256"] == V3_VERIFIER_PIN
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        receipt = {**plan, "http_206_and_crc_verified": True, "decoded_sha256": "a"*64,
                   "response_body_sha256": "b"*64}
        bad = json_bytes({**receipt, "first_byte": plan["first_byte"]-1})
        exclusive_write(folder/"receipt", bad)
        expect_stop(lambda: test_member(folder/"unopened", folder/"receipt", digest(bad)),
                    "held_exact_transport_receipt")
        exclusive_write(folder/"aggregate.safe.json", agg.read_bytes())
        # Even authentic safe envelopes cannot qualify absent owner attachments.
        failure = run([sys.executable, "-B", str(root/"offline_member.py"), "plan", "test",
                       "--footer", str(folder/"unopened-footer"), "--output", str(folder/"out"),
                       "--dev-directory", str(folder), "--dev-verifier", str(verify),
                       "--dev-verifier-sha256", V3_VERIFIER_PIN], capture_output=True, text=True)
        assert failure.returncode and "custody_path_is_not_regular" in failure.stderr
        assert not (folder/"out").exists()
    return {"real_parent_metadata_envelope_exact": True,
            "missing_private_dev_attachments_stop_before_test_metadata": True,
            "wrong_held_transport_geometry_rejected_before_member_path": True}


def main():
    documented()
    authority = exact_authority_boundary()
    train_raw, dev_raw, test_raw = (make_source(role, n)
                                     for role,n in (("train", 0), ("dev", 1000), ("test", 2000)))
    wording, train = read_role(json_bytes(train_raw), "train")
    wd, dev = read_role(json_bytes(dev_raw), "dev")
    assert wd == wording
    ids = tuple(d.native_id for d in dev[:24])
    secret = json_bytes({"study": V3_STUDY, "role": "dev", "rows": [
        {"author_document_id": idx, "row": hmac.new(NONCE,
            json_bytes([V3_STUDY,"document:dev",idx]),sha256).hexdigest()} for idx in ids]})
    assert read_v3_dev_roster(NONCE, secret) == ids
    expect_stop(lambda: read_v3_dev_roster(NONCE[::-1], secret), "owner_v3_nonce_binding")
    all_prev = train+dev
    up = {"strictly_generated": True}
    passed = held_release(wording, all_prev, json_bytes(test_raw), NO_EXTERNAL, NONCE, up, ids)
    independent = held_release(wording, all_prev, json_bytes(test_raw), NO_EXTERNAL, NONCE, up, ids,
                               independent=True)
    assert passed == independent
    good, blind, owner = passed
    assert good["publisher_role_documents"] == 123 and good["selected_rows"] == 64
    assert good["selected_distinct_template_pairs"] == 8
    assert all(len(row["spans"]) == 4 and not row["text"][row["spans"][3][0]:row["spans"][3][1]].strip()
               for row in parse_json(blind)["rows"])
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)/"case"
        writer(directory, *passed)
        _, held_docs = read_role(json_bytes(test_raw), "test")
        assert verify_existing(directory,*independent,all_prev+held_docs,wording)["rows"] == 64

    bad = deepcopy(test_raw)
    d = bad["documents"][1]
    d["annotation_sets"][0]["annotations"][HYPOTHESES[2*(d["id"]%8)]]["spans"].append(3)
    halted = held_release(wording, all_prev, json_bytes(bad), NO_EXTERNAL, NONCE, up, ids)
    diagnostic, b, k = halted
    assert diagnostic["source_stop_reason"] == "annotated_span_has_no_text" and b is None and k is None
    assert diagnostic["count_only"]["affected_documents"] == 1
    assert diagnostic["count_only"]["original_affected_gold_arity"] == {"3": 1}
    assert diagnostic["count_only"]["examined_author_docs"] == 123
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)/"stop"
        writer(directory, *halted)
        assert [p.name for p in directory.iterdir()] == ["aggregate.safe.json"]

    bridge = deepcopy(test_raw)
    d = bridge["documents"][0]
    d["text"], d["spans"], d["url"] = dev_raw["documents"][0]["text"], dev_raw["documents"][0]["spans"], dev[1].url
    stopped = held_release(wording, all_prev, json_bytes(bridge), NO_EXTERNAL, NONCE, up, ids)
    assert stopped[0]["development_components_joined_by_held_graph"] == 1 and stopped[1:] == (None,None)

    sparse = deepcopy(test_raw)
    for d in sparse["documents"]:
        labels = {h: {"choice": "NotMentioned", "spans": []} for h in HYPOTHESES}
        labels[HYPOTHESES[0]], labels[HYPOTHESES[1]] = (
            {"choice": "Entailment", "spans":[0]}, {"choice": "Entailment", "spans":[1]})
        d["annotation_sets"][0]["annotations"] = labels
    limited = held_release(wording, all_prev, json_bytes(sparse), NO_EXTERNAL, NONCE, up, ids)
    assert limited[0]["maximum_distinct_family_template_matching"] == 1 and limited[1:] == (None,None)

    print(json_bytes({"test_bodies_read": 0, "network_calls": 0, "test_generated_source_documents": 123,
          "test_generated_admitted_rows": 64, "test_generated_distinct_template_pairs": 8,
          "independent_byte_projection_and_owner_key": True, "annotated_blank_gold_is_count_only_stop": True,
          "unannotated_blanks_preserved_as_source_items": True, "prior_dev_nonce_mismatch_rejected": True,
          "held_links_between_selected_dev_components_stop": True, "diversity_floor_checked": True,
          **authority}).decode(),end="")


if __name__ == "__main__":
    main()
