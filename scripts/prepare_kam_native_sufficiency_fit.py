#!/usr/bin/env python3
"""Select document- and family-disjoint native sufficiency train and test pairs."""
import argparse
from collections import Counter
from pathlib import Path
import re
from zipfile import ZipFile

from audit_kam_natural_data import stable
from kam_adapter_preservation import digest
from kam_math_kl_protocol import write_json
from prepare_kam_evidence_loss import doc_keys, read
from prepare_kam_musique_answerability import PROTOCOL as PACK_PROTOCOL, collect_native_pairs, member, pack
from prepare_kam_musique_lexical_challenge import paragraph, question_key


PROTOCOL = "kam-native-sufficiency-fit-v1"
DEPTHS = (2, 3)
SIZE_PER_DEPTH = 64
SOURCE_CAP = 96
MIN_TEST_PER_DEPTH = 48


def candidate(pair, prior_docs, prior_text, blocked_keys, allow_any_missing):
    positive, negative = pair[True], pair[False]
    steps = positive["question_decomposition"]
    depth = len(steps)
    key = question_key(positive["question"])
    if depth not in DEPTHS or key in prior_text:
        return None
    if len(positive["paragraphs"]) != 20 or len(negative["paragraphs"]) != 20:
        return None
    present, missing = ([paragraph(p) for p in r["paragraphs"]] for r in (positive, negative))
    marked = [s["paragraph_support_idx"] for s in steps]
    assert all(positive["paragraphs"][i]["is_supporting"] for i in marked)
    support = [present[i]["id"] for i in marked]
    if not prior_docs.isdisjoint(support):
        return None
    absence = [i for i, d in enumerate(support) if d not in {p["id"] for p in missing}]
    if not absence or (not allow_any_missing and (len(absence) != 1 or absence[0] == depth-1)):
        return None
    doc_hashes = {stable(k) for d in (*present, *missing) for k in doc_keys(d)}
    if not blocked_keys.isdisjoint(doc_hashes):
        return None
    aliases = {positive["answer"], *positive["answer_aliases"]} - {""}
    mentions = {s["answer"] for s in steps if len(s["answer"]) >= 3}
    family = re.sub(r"#\d+", "<earlier-answer>", steps[-1]["question"].casefold()).strip(" ?.")
    shared = len({d["id"] for d in present} & {d["id"] for d in missing})
    fixture = {"id": positive["id"], "question": positive["question"], "depth": depth, "family": stable(family),
        "present": present, "missing": missing, "support_ids": support,
        "support_titles": [stable(doc_keys(present[i])[1]) for i in marked], "removed_step": absence[0],
        "missing_steps": absence, "terminal_missing": depth - 1 in absence,
        "shared_native_documents": shared,
        "support_checks": [{"doc": support[i], "literals": sorted({step["answer"]} | (aliases if i == depth-1 else set()))}
                           for i, step in enumerate(steps)],
        "fill_terms": sorted(t for t in aliases | mentions if len(t) >= 3)}
    return fixture, doc_hashes, key


def choose(rows, disallowed_families, salt):
    chosen, families, wording, keys = [], Counter(), set(), set()
    counts = Counter()
    order = sorted(rows, key=lambda r: (-r[0]["shared_native_documents"], stable(PROTOCOL + salt + r[0]["id"])))
    for row, docs, text in order:
        if text in wording or row["family"] in disallowed_families or families[row["family"]] >= 2:
            continue
        depth = row["depth"]
        if counts[depth] == SOURCE_CAP:
            continue
        chosen.append(row)
        families[row["family"]] += 1
        wording.add(text)
        keys.update(docs)
        counts[depth] += 1
    return chosen, set(families), wording, keys, counts


def select(archive, source_receipt, evidence, evidence_documents, earlier_full, out, *, allow_any_missing=False):
    assert digest(archive) == read(source_receipt)["archive_sha256"]
    training, hashes, previous = map(read, (evidence, evidence_documents, earlier_full))
    assert hashes["training_manifest_sha256"] == digest(evidence) == previous["evidence_training_sha256"]
    used_ids = {r["id"] for r in (*training["questions"], *previous["cases"])}
    used_docs = {d for r in previous["cases"] for d in (*r["support_ids"], *r["supplemental_ids"],
                *r["native_document_ids"]["present"], *r["native_document_ids"]["missing"])}
    forbidden_family = {r["family"] for r in previous["cases"]}
    blocked = set(hashes["document_key_hashes"])
    blocked_words = {r["question_sha256"] for r in training["questions"]}
    with ZipFile(archive) as release:
        dev, dev_sha = member(release, "dev")
        train, train_sha = member(release, "train")
    assert previous["dev_member_sha256"] == dev_sha and previous["train_member_sha256"] == train_sha
    for r in (*dev, *train):
        if r["id"] in used_ids:
            blocked_words.add(question_key(r["question"]))
        for p in r["paragraphs"]:
            d = paragraph(p)
            if d["id"] in used_docs:
                blocked.update(stable(k) for k in doc_keys(d))
    test_candidates = [one for pair in collect_native_pairs(dev, used_ids).values()
                       if (one := candidate(pair, used_docs, blocked_words, blocked, allow_any_missing)) is not None]
    test, test_family, test_words, test_keys, test_counts = choose(test_candidates, forbidden_family, "test")
    training_candidates = [one for pair in collect_native_pairs(train, used_ids).values()
                           if (one := candidate(pair, used_docs, blocked_words | test_words, blocked | test_keys,
                                               allow_any_missing)) is not None]
    fit, fit_family, fit_words, fit_keys, fit_counts = choose(training_candidates, forbidden_family | test_family, "fit")
    assert fit_family.isdisjoint(test_family) and fit_words.isdisjoint(test_words) and fit_keys.isdisjoint(test_keys)
    assert {r["id"] for r in fit}.isdisjoint(r["id"] for r in test)
    common = {"archive_sha256": digest(archive), "train_member_sha256": train_sha, "dev_member_sha256": dev_sha,
              "evidence_training_sha256": digest(evidence), "training_documents_sha256": digest(evidence_documents),
              "prior_native_panel_sha256": digest(earlier_full)}
    status = {"protocol": PROTOCOL, "allow_any_missing": allow_any_missing,
              "raw_test_by_depth": test_counts, "raw_fit_by_depth": fit_counts,
              "test_source_eligible": len(test_candidates), "fit_source_eligible": len(training_candidates),
              "test_unique_document_keys": len(test_keys), "fit_unique_document_keys": len(fit_keys)} | common
    status["eligible"] = all(min(c[d] for d in DEPTHS) >= SIZE_PER_DEPTH for c in (test_counts, fit_counts))
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "source-audit.json", status)
    if not status["eligible"]:
        return
    for design, split, rows in (("fit", "train", fit), ("test", "dev", test)):
        dest = out / design
        dest.mkdir(exist_ok=True)
        receipt = common | {"protocol": PACK_PROTOCOL, "publisher_split": split, "design": design, "eligible": True}
        write_json(dest / "eligibility.json", receipt)
        write_json(dest / "native-pairs.json", receipt | {"cases": rows})


def pack_fixtures(root, out):
    assert read(out / "source-audit.json")["eligible"]
    counts, hashes = {}, {}
    for label in ("fit", "test"):
        dest = out / label
        pack(root, dest, depths=DEPTHS, per_depth=SIZE_PER_DEPTH)
        eligibility = dest / "input-eligibility.json"
        counts[label] = read(eligibility)["frozen_per_depth"]
        hashes[f"{label}_eligibility_sha256"] = digest(eligibility)
        manifest = dest / "manifest.json"
        if manifest.is_file():
            hashes[f"{label}_manifest_sha256"] = digest(manifest)
    passed = counts["fit"] == SIZE_PER_DEPTH and counts["test"] >= MIN_TEST_PER_DEPTH
    write_json(out / "input-audit.json", {"protocol": PROTOCOL, "passed": passed, "pairs_per_depth": counts} | hashes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    a = modes.add_parser("select")
    for name in ("archive", "source_receipt", "evidence", "evidence_documents", "earlier_full", "out"):
        a.add_argument(name, type=Path)
    a.add_argument("--allow-any-missing", action="store_true")
    b = modes.add_parser("pack")
    for name in ("root", "out"):
        b.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.mode == "select":
        select(args.archive, args.source_receipt, args.evidence, args.evidence_documents, args.earlier_full, args.out,
               allow_any_missing=args.allow_any_missing)
    else:
        pack_fixtures(args.root,args.out)
