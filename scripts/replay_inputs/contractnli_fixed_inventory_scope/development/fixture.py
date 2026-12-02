"""Generated-only replay of the offline member and projector custody boundaries."""
from collections import Counter
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from subprocess import run
import sys
from tempfile import TemporaryDirectory

from projector import (EXPECTED, PREVIOUS, derive, input_member, prior_attestation, read_role, verify_existing,
                       writer)
from scope import (FORMATS, HYPOTHESES, MEMBERS, PARENT_PROTOCOL, PARENT_STUDY, PROTOCOL, STUDY, TRAIN_PIN, V2_STUDY, check_dev_authority,
                   digest, documented, exclusive_write, json_bytes, parse_json)
from verify_dev_parent import authenticate_bridge, expected_member, verify_parent

AUTHOR_COUNTS = {"train": EXPECTED["train"], "dev": EXPECTED["dev"], "test": EXPECTED["test"]}
UNAVAILABLE = {"status": "unavailable", "provenance_sha256": None, "scope": "generated", "accessions": []}
NONCE = bytes(range(32))
SECOND_NONCE = NONCE[::-1]
SYNTHETIC_ACCESSION = "012345678922000001"


def expect_stop(fn, error):
    try:
        fn()
    except ValueError as exc:
        assert error in str(exc), str(exc)
        return
    raise AssertionError(f"Expected stop containing {error}")


def word(i):
    return "".join(chr(97 + int(i // 26**j % 26)) for j in range(5))


def role_blob(role, start):
    idx = start
    documents = []
    for form, amount in zip(FORMATS, AUTHOR_COUNTS[role], strict=True):
        for _ in range(amount):
            stub = word(idx)
            spans = ["the café " + " ".join(f"x{stub}{word(j)}" for j in range(12)),
                     "clause " + " ".join(f"y{stub}{word(j)}" for j in range(12)),
                     "schedule " + " ".join(f"z{stub}{word(j)}" for j in range(12)), " \t\u00a0"]
            text = "\n".join(spans)
            offset, intervals = 0, []
            for passage in spans:
                intervals.append([offset, offset + len(passage)])
                offset += len(passage) + 1
            first, second = 2*(idx % 8), 2*(idx % 8) + 1
            annotation = {h: {"choice": "NotMentioned", "spans": []} for h in HYPOTHESES}
            annotation[HYPOTHESES[first]] = {"choice": "Entailment", "spans": [2, 0]}
            annotation[HYPOTHESES[second]] = {"choice": "Entailment", "spans": [1, 2]}
            documents.append({
                "id": idx, "url": f"https://archive.example/{stub}", "file_name": "generated",
                "document_type": form, "text": text, "spans": intervals,
                "annotation_sets": [{"annotations": annotation}],
            })
            idx += 1
    return {"documents": documents, "labels": {
        key: {"hypothesis": f"Generated proposition {i}."} for i, key in enumerate(HYPOTHESES)
    }}


def qualification_fixtures(train_raw, dev_raw, test_raw):
    wording, train = read_role(json_bytes(train_raw), "train")
    wd, dev = read_role(json_bytes(dev_raw), "dev")
    wt, test = read_role(json_bytes(test_raw), "test")
    assert wd == wt == wording
    records = train + dev + test
    upstream = {"source_generated_for_fixture": True}
    bundle = derive("dev", wording, train + dev, UNAVAILABLE, NONCE, upstream)
    status, carrier, key = bundle
    assert status["selected_rows"] == 24
    assert (status, carrier, key) == derive("dev", wording, train + dev, UNAVAILABLE, NONCE,
                                          upstream, independent=True)
    key_rows = parse_json(key)["rows"]
    selected_ids = tuple(row["author_document_id"] for row in key_rows)
    changed_key = parse_json(derive("dev", wording, train + dev, UNAVAILABLE, SECOND_NONCE,
                                   upstream)[2])["rows"]
    assert [x["author_document_id"] for x in changed_key] == list(selected_ids)
    assert [x["gold"] for x in changed_key] == [x["gold"] for x in key_rows]
    assert all(x["row"] != y["row"] for x, y in zip(changed_key, key_rows, strict=True))
    assert all(set(x) == {"row", "text", "spans", "hypotheses"} for x in parse_json(carrier)["rows"])
    assert all(len(row["spans"]) == 4 and row["text"][row["spans"][3][0]:row["spans"][3][1]] == " \t\u00a0"
               for row in parse_json(carrier)["rows"])

    # Same geometry, swapped support assignments. There must be no label information in its carrier.
    remap = {0: 1, 1: 0, 2: 2}
    swapped = [replace(d, gold={h: (choice, tuple(sorted(remap[i] for i in spans)))
                               for h, (choice, spans) in d.gold.items()}) for d in dev]
    swapped_bundle = derive("dev", wording, train + swapped, UNAVAILABLE, NONCE, upstream)
    assert swapped_bundle[1] == carrier and swapped_bundle[2] != key

    test_bundle = derive("test", wording, records, UNAVAILABLE, NONCE, upstream, selected_ids)
    held = test_bundle[0]
    assert held["selected_rows"] == 64 and held["selected_distinct_template_pairs"] == 8
    assert test_bundle == derive("test", wording, records, UNAVAILABLE, NONCE, upstream,
                                 selected_ids, independent=True)

    limited = {h: ("NotMentioned", ()) for h in HYPOTHESES}
    limited[HYPOTHESES[0]], limited[HYPOTHESES[1]] = ("Entailment", (0,)), ("Entailment", (1,))
    homogenous = [replace(doc, gold=limited) for doc in test]
    failed = derive("test", wording, train + dev + homogenous, UNAVAILABLE, NONCE, upstream, selected_ids)
    assert failed[0]["status"] == "source_stop" and failed[1:] == (None, None)
    assert failed[0]["maximum_distinct_family_template_matching"] == 1

    direct = [replace(test[0], text=train[0].text, spans=train[0].spans),
              replace(test[1], url=test[0].url), replace(test[2], url=dev[0].url),
              replace(test[3], url=f"https://www.sec.gov/archives/edgar/data/1/{SYNTHETIC_ACCESSION}/unit")]
    prior = {"status": "verified_partial", "provenance_sha256": "e"*64, "scope": "generated",
             "accessions": [SYNTHETIC_ACCESSION]}
    excluded = derive("test", wording, train + dev + direct + test[4:], prior, NONCE, upstream,
                      selected_ids)[0]
    assert excluded["component_blocks"] == {"train": 1, "dev": 1, "prior_external": 1}
    assert excluded["qualifying_components"] == len(test) - 4

    chosen = {doc.native_id: doc for doc in dev}
    first, second = (chosen[x] for x in selected_ids[:2])
    bridge = replace(test[0], text=first.text, spans=first.spans, url=second.url)
    bridged = derive("test", wording, train + dev + [bridge] + test[1:], UNAVAILABLE, NONCE, upstream,
                     selected_ids)
    assert bridged[0]["development_components_joined_by_held_graph"] == 1 and bridged[1:] == (None, None)

    with TemporaryDirectory() as scratch:
        subj = Path(scratch) / "dev"
        writer(subj, *bundle)
        check = verify_existing(subj, *bundle, train + dev, wording)
        proof = Path(scratch) / "dev-independent.safe.json"
        receipt = json_bytes(check)
        exclusive_write(proof, receipt)
        assert check_dev_authority(subj, proof, digest(receipt))[0] == status
        assert (subj.stat().st_mode & 0o777) == 0o700
        assert ((subj / "owner-key.private.json").stat().st_mode & 0o777) == 0o600
        assert ((subj / "reader.private.json").stat().st_mode & 0o777) == 0o600
        # A byte change to a prior sealed reader fails the independent verifier.
        with (subj / "reader.private.json").open("ab") as f:
            f.write(b" ")
        expect_stop(lambda: verify_existing(subj, *bundle), "independent_carrier_or_key_mismatch")
        expect_stop(lambda: check_dev_authority(subj, proof, digest(receipt)), "custody_digest")
        expect_stop(lambda: check_dev_authority(subj, proof, "e"*64), "custody_digest")
        target = Path(scratch) / "stop"
        writer(target, *failed)
        assert [p.name for p in target.iterdir()] == ["aggregate.safe.json"]
    return {"dev_selected": 24, "test_selected": 64, "test_template_pairs": 8,
            "distinct_template_stop": True, "partition_replay": True, "test_dev_bridge_stop": True,
            "doc_codepoint_offsets_and_all_shared_spans_preserved": True,
            "transitive_train_component_dev_component_and_external_accession_excluded": True,
            "carrier_invariant_under_same_geometry_gold_swap": True}


def source_failures(blob):
    faults = {
        "annotation_evidence_consistency": lambda row: row["annotation_sets"][0]["annotations"][
            HYPOTHESES[row["id"] % 8 * 2]]["spans"].append(0),
        "span_interval_not_canonical": lambda row: row["spans"][2].__setitem__(0, 1),
        "author_document_identity": lambda row: row.__setitem__("document_type", "unpublished-type"),
        "span_interval_shape": lambda row: row["spans"][0].__setitem__(0, False),
        "author_annotation_value": lambda row: row["annotation_sets"][0]["annotations"][
            HYPOTHESES[row["id"] % 8 * 2]]["spans"].append(1001),
    }
    for expected, mutate in faults.items():
        changed = deepcopy(blob)
        mutate(changed["documents"][0])
        expect_stop(lambda: read_role(json_bytes(changed), "dev"), expected)
    blank = {"study": PARENT_STUDY, "protocol_sha256": PARENT_PROTOCOL, "owner_reviewed_reservation_scope": True,
             "train_member_sha256": TRAIN_PIN, "prior_contractnli_studies": PREVIOUS,
             "external_sec": UNAVAILABLE}
    assert prior_attestation(json_bytes(blank)) == UNAVAILABLE
    expect_stop(lambda: prior_attestation(json_bytes({**blank, "prior_contractnli_studies": []})),
                "attested_prior_scope")
    expect_stop(lambda: parse_json(b'{"id":1,"id":2}'), "duplicate_JSON_key")

    root = Path(__file__).resolve().parent
    args = ["--train", "/unopened", "--dev", "/unopened", "--dev-receipt", "/unopened",
            "--dev-receipt-sha256", "0"*64, "--attestation", "/unopened", "--attestation-sha256",
            "0"*64, "--nonce", "/unopened", "--output", "/unopened"]
    for phase, extra, message in (
        ("test", [], "invalid choice: 'test'"),
        ("dev", ["--test", "/unopened"], "unrecognized arguments: --test"),
    ):
        proc = run([sys.executable, "-B", str(root/"projector.py"), "project", phase, *args, *extra],
                   capture_output=True, text=True, check=False)
        assert proc.returncode and message in proc.stderr and "not_regular" not in proc.stderr
    contiguous = deepcopy(blob)
    contiguous["labels"]["nda-6"] = contiguous["labels"].pop("nda-20")
    expect_stop(lambda: read_role(json_bytes(contiguous), "dev"), "author_hypothesis_ids")
    return len(faults)+5


def bridge_fixture():
    root = Path(__file__).resolve().parent
    safe = root / "parent-v1-safe-receipts"
    bridge = verify_parent(safe)
    expected = json_bytes(bridge)
    assert expected == (root / "dev-transport-v1-bridge.safe.json").read_bytes()
    assert authenticate_bridge(bridge) == expected_member()
    assert bridge["parent_study"] == PARENT_STUDY and bridge["study"] == V2_STUDY
    with TemporaryDirectory() as td:
        mock = Path(td)
        changed = mock / "verify-dev.safe.json"
        exclusive_write(changed, expected)
        unopened = mock / "never-created"
        expect_stop(lambda: input_member(unopened, changed, digest(expected), "dev"),
                    "custody_path_is_not_regular")
        old = safe / "dev-member.safe.json"
        expect_stop(lambda: input_member(unopened, old, digest(old.read_bytes()), "dev"),
                    "v3_requires_exact_v2_dev_bridge")
        for source in safe.glob("*.safe.json"):
            raw = source.read_bytes()
            exclusive_write(mock / source.name, raw+b" " if "response" in source.name else raw)
        expect_stop(lambda: verify_parent(mock), "custody_digest")
    return {"v1_safe_transport_receipts_reauthenticated": 3,
            "direct_v1_member_use_rejected_before_native_path": True,
            "changed_parent_header_receipt_rejected": True,
            "original_spaced_hypothesis_id_set_exact": list(HYPOTHESES)}

def quarantine_fixture(train, dev, test):
    copied_dev = deepcopy(dev)
    a, b = copied_dev["documents"][:2]
    aid, bid = a["id"], b["id"]
    affected_h = HYPOTHESES[aid % 8 * 2]
    a["annotation_sets"][0]["annotations"][affected_h]["spans"].append(3)
    b["url"] = a["url"]  # Other group member has clean labels.
    wording, base = read_role(json_bytes(train), "train")
    _, pending = read_role(json_bytes(copied_dev), "dev")
    assert pending[0].has_blank_gold and not pending[1].has_blank_gold
    assert pending[0].gold[affected_h] == ("Entailment", (0, 2, 3))
    prior = {"only_generated_fixture": True}
    release = derive("dev", wording, base+pending, UNAVAILABLE, NONCE, prior)
    main, _, key = release
    assert main["status"] == "admitted" and main["selected_rows"] == 24
    assert main["component_blocks"]["dev_blank_gold_component"] == 1
    assert main["whitespace_gold_component_dev_document_quarantine"] == 2
    assert main["qualifying_components"] == 59
    source = parse_json(key)["rows"]
    assert {r["author_document_id"] for r in source}.isdisjoint({aid,bid})
    assert release == derive("dev", wording, base+pending, UNAVAILABLE, NONCE, prior, independent=True)

    bad_test = deepcopy(test)
    first = bad_test["documents"][0]
    first["annotation_sets"][0]["annotations"][HYPOTHESES[first["id"] % 8 * 2]]["spans"].append(3)
    expect_stop(lambda: read_role(json_bytes(bad_test), "test"), "annotated_span_has_no_text")
    return {"generated_quarantined_component_documents": 2,
            "anomalous_gold_membership_preserved_in_custody_parse": True,
            "full_component_excluded_independently": True,
            "strict_nondev_blank_gold_rejection": True,
            "test_role_cli_not_implemented": True}

def main():
    documented()
    train, dev, test = (role_blob("train", 0), role_blob("dev", 1_000), role_blob("test", 2_000))
    evidence = qualification_fixtures(train, dev, test)
    print(json.dumps({"native_member_or_model_reads": 0, "network_calls": 0,
                      "schema_or_custody_stop_cases": source_failures(dev), **evidence,
                      **bridge_fixture(), **quarantine_fixture(train, dev, test)},
                     sort_keys=True))


if __name__ == "__main__":
    main()
