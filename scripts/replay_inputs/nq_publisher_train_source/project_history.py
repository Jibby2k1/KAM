#!/usr/bin/env python3
"""Optional, owner-only reconstruction of named NQ cross-domain reservations."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import file_digest, sha256
from html import unescape
import json
import os
from pathlib import Path
import re
from unicodedata import normalize as unicode_normalize
from zipfile import ZipFile

from source_components import Key, article_keys, canonical_id, exact_text, legacy_title, require


STUDY = "kam-nq-fresh-cross-domain-reservations-v1"
NQ_SOURCES = {
    "nq-dev-0002.parquet": "271d3f56a53d39f96edf2d19f9b0025acf3e6d12fb3d7cf3d302f18376dbf679",
    "nq-dev-0004.parquet": "0f49638e62bbdb55361fd402b49507b400ec2fc31a928193b84649c966b8abdc",
    "nq-fresh-00000.parquet": "348fb27f787e68e1c6389d0fdc3453a41fc66321ec30a2f3c451f1ef82d07c20",
    "nq-fresh-00001.parquet": "5be65bc20b859c5ca6041043507fbc8f34224192a70e5e767dcb2876f04468a4",
    "nq-fresh-00003.parquet": "4d1df3bea63e9bb567bdf3b87e8955b947f8c6f998bded0840c01bb9a13968bc",
}
HOTPOT_ARCHIVE = {
    "retrieval.json": "a5f518fd5a2c5639be763b4042996bcbfd905db192acd787f1ffe986ad58136d",
    "data-manifest.json": "ab36df349971a6fab522706ad69a02af2ad51badf1c065026376279bb005409e",
}
HOTPOT_PUBLISHER = (
    "76d3bb3048a7cc73c1958107c0c5872a00d7e7d00c105b81e92f6769e7822e68",
    "713661628434fbb19fff7392e2e321e4ed107e3c7c7784d0690946e5f722763f",
)
EVIDENCE_FIT = "9924d2016bc697f733a828b12825d29c048b055708429242598f0336debc8cbb"
GENERATION_FIT = "acc911110e92808e251d77da46570b8d07aabbb74403a3b3264699eba941e3e0"
MUSIQUE_ZIP = "98f839bf2fd5319f5c688aed77901a6d5c30b3b9f9f691ab9a8ecafb045ee0cd"
MUSIQUE_MEMBER = "data/musique_full_v1.0_train.jsonl"
LOCKED_ROLES = {
    "twowiki_natural_fit64": ("afbd738625925964b4995c8359ea73e942c6347b5d9b52a243cc8a254ec1a75e", 64),
    "musique_natural_development": ("077f6857e38d83afb4d0fa0aa218a5519e277bfc7d7d3e8a66113fdbeb6733e4", 8),
    "musique_natural_held": ("d85251c22aafcaeb325bc7c3ac4d3d49f0667df244175df3cfb9f8b9275521c", 96),
}
NQ_ROLE = "nq_source_visible_historical_articles"
HOTPOT_ROLE = "hotpot_live_development"
GEN_ROLE = "musique_generation_reader_fit"
EVIDENCE_ROLE = "hotpot_reader_evidence_fit"
PIN = re.compile(r"[0-9a-f]{64}\Z")
PARAGRAPH_START = re.compile(r"<p(?:\s[^<>]*)?>\Z", flags=re.IGNORECASE)
PARAGRAPH_END = re.compile(r"</p\s*>\Z", flags=re.IGNORECASE)
INTERNAL_END = re.compile(r"""[.!?][”’"'»)\]]*\s""")


@dataclass(frozen=True)
class Projection:
    role: str
    authorities: tuple[str, ...]
    records: tuple[frozenset, ...]
    status: str
    counts: dict


def raw_digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def signed_file(path, expected):
    require(PIN.fullmatch(expected) and raw_digest(path) == expected, "a historical input commitment differs")
    return path


def signed_json(path, expected):
    data = path.read_bytes()
    require(PIN.fullmatch(expected) and sha256(data).hexdigest() == expected, "a historical input commitment differs")
    return json.loads(data)


def rectangular(value, keys):
    if type(value) is str:
        value = json.loads(value)
    if type(value) is dict:
        require(all(type(value.get(key)) is list for key in keys), "invalid nested publisher columns")
        return list(zip(*(value[k] for k in keys), strict=True))
    require(type(value) is list and all(isinstance(item, (tuple, list)) and len(item) == len(keys) for item in value),
            "invalid publisher pair list")
    return value


def informative(sentence):
    require(type(sentence) is str, "publisher witness sentence is not text")
    words = re.findall(r"\w+", unicode_normalize("NFKC", unescape(sentence)).casefold())
    return sentence.endswith((".", "!", "?")) and len(words) >= 8 and len(set(words)) >= 5


def known_nq_witnesses(annotation, words, markup):
    """Only a conservative whole terminal-marked sentence in a complete prose candidate."""
    require(type(annotation) is dict and type(annotation.get("long_answer")) is list,
            "invalid historical NQ annotation projection")
    complete, annotated = set(), False
    for item in annotation["long_answer"]:
        start, stop, candidate = (item[name] for name in ("start_token", "end_token", "candidate_index"))
        require(all(type(x) is int for x in (start, stop, candidate)), "invalid NQ long-answer coordinates")
        if candidate < 0:
            continue
        annotated = True
        if not (0 <= start < stop <= len(words) and markup[start] and markup[stop - 1]
                and PARAGRAPH_START.fullmatch(words[start].strip()) and PARAGRAPH_END.fullmatch(words[stop - 1].strip())):
            continue
        text = " ".join(word for word, is_tag in zip(words[start:stop], markup[start:stop], strict=True) if not is_tag)
        if informative(text) and not INTERNAL_END.search(text):
            complete.add(text)
    return sorted(complete), annotated


def nq_rows_projection(rows, anchors, authority):
    joined, conflicts, mismatches = {}, set(), set()
    for row in rows:
        identity = canonical_id(row["id"])
        if identity not in anchors or identity in conflicts:
            continue
        title, question, fields = row["document"]["title"], row["question"]["text"], row["document"]["tokens"]
        tokens, markup = fields["token"], fields["is_html"]
        require(type(tokens) is list and type(markup) is list and len(tokens) == len(markup)
                and all(type(x) is str for x in tokens) and all(type(x) is bool for x in markup),
                "invalid historical NQ document columns")
        body = " ".join(w for w, m in zip(tokens, markup, strict=True) if not m)
        witnesses, annotated = known_nq_witnesses(row["annotations"], tokens, markup)
        if not exact_text(body):
            mismatches.add(identity)
            continue
        body_key = sha256(exact_text(body).encode()).hexdigest()
        keys = article_keys(publisher_id=identity, page=title, question=question, complete_body=body,
                            witnessed_sentences=witnesses)
        legacy_identity = {key for key in keys if key.namespace in ("legacy_title", "legacy_query_words")}
        expected = {key for key in anchors[identity] if key.namespace in ("legacy_title", "legacy_query_words")}
        if legacy_identity != expected or len(expected) != 2:
            mismatches.add(identity)
            continue
        if identity in joined:
            existing, old_body, old_annotated = joined[identity]
            if old_body != body_key:
                joined.pop(identity)
                conflicts.add(identity)
                continue
            keys = keys | existing
            annotated = annotated or old_annotated
        joined[identity] = (keys | anchors[identity], body_key, annotated)
    for bad in mismatches:
        joined.pop(bad, None)
    records = tuple(record for record, _, _ in joined.values())
    counts = {
        "expected_nq_publisher_rows": len(anchors), "recovered_source_visible_bodies": len(records),
        "conflicting_historical_source_ids": len(conflicts),
        "unresolved_ids_with_identity_mismatch": len(mismatches),
        "rows_with_any_non_null_long_annotation": sum(a for _, _, a in joined.values()),
        "rows_with_conservative_whole_witness_sentence": sum(
            any(key.namespace == "witness_exact" for key in r) for r in records),
        "unrecovered_nq_publisher_rows": len(anchors) - len(records),
        "original_rendered_body_parity_verified": False,
    }
    status = "verified_projection" if len(records) == len(anchors) else "partial_projection"
    return Projection(NQ_ROLE, tuple(authority), records, status, counts)


def project_hotpot(retrieval, manifest, publisher_rows, authority, cohorts):
    require(manifest["protocol"] == "kam-live-token-transfer-v1" and manifest["counts"] == cohorts,
            "unexpected historical Hotpot live role")
    require(len(retrieval) == sum(cohorts.values()) and len({case["id"] for case in retrieval}) == len(retrieval),
            "historical Hotpot case roster size differs")
    require(Counter(case["cohort"] for case in retrieval) == cohorts, "historical Hotpot cohort counts differ")
    require(manifest["cases"] == [
        {"id": case["id"], "cohort": case["cohort"], "titles": [sha256(legacy_title(t).encode()).hexdigest()
                                                               for t in case["titles"]]}
        for case in retrieval
    ], "historical Hotpot public roster hashes differ")
    ids = {row["id"] for row in retrieval}
    native = {}
    for row in publisher_rows:
        if row["id"] in ids:
            require(row["id"] not in native, "historical Hotpot publisher row is duplicated")
            native[row["id"]] = row
    records, whole, authored = [], 0, 0
    for case in retrieval:
        question, titles, passages = (case[key] for key in ("question", "titles", "passages"))
        require(type(titles) is list and type(passages) is list and len(titles) == len(passages) == len(set(titles)) == 3,
                "historical Hotpot displayed document roster differs")
        reference = native.get(case["id"])
        facts, context = defaultdict(set), {}
        if reference is not None:
            require(reference["question"] == question, "historical Hotpot question did not reproduce")
            pairs = rectangular(reference["context"], ("title", "sentences"))
            context = dict(pairs)
            require(len(context) == len(pairs), "historical Hotpot context titles repeat")
            for title, position in rectangular(reference["supporting_facts"], ("title", "sent_id")):
                require(title in context and type(position) is int and 0 <= position < len(context[title]),
                        "historical Hotpot support indices differ")
                facts[title].add(position)
            require(set(facts) == set(titles[:2]), "historical Hotpot support titles differ")
        records.append(article_keys(question=question))
        for title, passage in zip(titles, passages, strict=True):
            expected_prefix = title + ". "
            require(passage.startswith(expected_prefix) and bool(passage[len(expected_prefix):].strip()),
                    "historical Hotpot retained passage wrapper differs")
            body = passage[len(expected_prefix):]
            witnesses = []
            if reference is not None:
                require(title in context and body == " ".join(context[title]), "historical Hotpot source body differs")
                whole += 1
                witnesses = [context[title][index] for index in sorted(facts.get(title, ()))
                             if informative(context[title][index])]
                authored += len(witnesses)
            records.append(article_keys(page=title, complete_body=body, witnessed_sentences=witnesses))
    return Projection(HOTPOT_ROLE, tuple(authority), tuple(records),
                      "verified_projection" if len(native) == len(ids) else "partial_projection", {
                          "locked_cases": len(ids), "publisher_rows_joined": len(native),
                          "retained_passages": 3 * len(ids),
                          "publisher_context_passages_reproduced": whole,
                          "informative_publisher_witness_sentences": authored,
                          "rendered_full_wikipedia_page_verified": False,
                      })


def project_passage_role(role, rows, authority, expected, require_two_gold=False):
    require(len(rows) == expected and len({row["id"] for row in rows}) == expected,
            "historical locked passage role roster differs")
    records, documents, supported = [], 0, 0
    for row in rows:
        paragraphs = row["paragraphs"]
        require(row.get("answerable") is True and type(paragraphs) is list and bool(paragraphs),
                "historical passage row does not match the registered answerable role")
        require(all(type(p.get("is_supporting")) is bool for p in paragraphs), "invalid registered passage role flag")
        if require_two_gold:
            require(sum(p["is_supporting"] for p in paragraphs) == 2, "historical two-gold role differs")
        records.append(article_keys(question=row["question"]))
        # Each retained passage receives its own article key. A question never joins unrelated articles.
        for p in paragraphs:
            text = p["paragraph_text"]
            require(type(text) is str and type(p["title"]) is str and bool(exact_text(text)),
                    "historical passage text or title is missing")
            records.append(article_keys(page=p["title"], complete_body=text))
            documents += 1
            supported += p["is_supporting"]
    return Projection(role, tuple(authority), tuple(records), "verified_projection", {
        "locked_cases": expected, "retained_passages": documents, "source_supporting_passage_count": supported,
        "publisher_witness_sentence_offsets_verified": False, "rendered_full_wikipedia_page_verified": False,
    })


def recover_musique(zip_path, zip_pin, generation, generation_pin, member=MUSIQUE_MEMBER):
    signed_file(zip_path, zip_pin)
    wanted = {row["id"] for row in generation["cases"]}
    official_pin = generation["gold_member_sha256"]
    require(len(wanted) == len(generation["cases"]) and bool(wanted) and PIN.fullmatch(official_pin),
            "historical generation reader membership changed")
    rows, member_hash = [], sha256()
    with ZipFile(zip_path) as archive:
        require(sum(name == member for name in archive.namelist()) == 1, "historical publisher member is ambiguous")
        with archive.open(member) as stream:
            for line in stream:
                member_hash.update(line)
                if line.strip():
                    row = json.loads(line)
                    if row["id"] in wanted:
                        rows.append(row)
    require(member_hash.hexdigest() == official_pin and {row["id"] for row in rows} == wanted,
            "historical generation reader publisher member or membership failed replay")
    return project_passage_role(GEN_ROLE, rows, (generation_pin, zip_pin, official_pin), len(wanted))


def evidence_fit(data, pin, count=128):
    rows = data["questions"]
    require(len(rows) == count and len({row["id"] for row in rows}) == count,
            "historical reader fit question roster differs")
    records = []
    for row in rows:
        titles = row["evidence_title_sha256"]
        require(type(titles) is list and len(titles) == 3 and len(set(titles)) == 3,
                "historical reader fitted title roster differs")
        records.append(frozenset((Key("legacy_query_words", row["question_sha256"]),)))
        records.extend(frozenset((Key("legacy_title", title),)) for title in titles)
    return Projection(EVIDENCE_ROLE, (pin,), tuple(records), "partial_projection", {
        "locked_case_question_fingerprints": count, "typed_title_commitments": 3 * count,
        "passage_bodies_recovered": 0,
    })


def capsule(projections, unavailable):
    sources, entries, details = [], [], {}
    for projection in sorted(projections, key=lambda p: p.role):
        require(projection.role not in details and projection.role not in unavailable and projection.records
                and len(projection.authorities) > 0 and all(PIN.fullmatch(pin) for pin in projection.authorities),
                "projection has an ambiguous role or lacks authority")
        unique = sorted({tuple(sorted(keys)) for keys in projection.records if keys})
        require(len(unique) > 0, "role has no typed reservation keys")
        sources.append({"role": projection.role, "authority_sha256": sorted(set(projection.authorities)),
                        "status": projection.status})
        entries.extend({"role": projection.role, "keys": [[key.namespace, key.value] for key in keys]} for keys in unique)
        counts = Counter(key.namespace for key in set().union(*map(set, unique)))
        details[projection.role] = projection.counts | {
            "status": projection.status, "independent_reservation_records": len(unique),
            "distinct_keys_by_namespace": dict(sorted(counts.items())),
        }
    missing = [{"role": role, "reason": reason} for role, reason in sorted(unavailable.items())]
    return {"study": STUDY, "sources": sources, "entries": entries, "unavailable": missing}, {
        "study": "kam-nq-fresh-cross-domain-reservations-coverage-v1", "roles": details,
        "unavailable": missing, "model_evaluated": False, "private_rows_exported": False,
        "scope": "named_exact_and_partial_history_only",
    }


def parquet_rows(files, columns):
    import pyarrow.parquet as pq

    for path in files:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=64, columns=columns):
            yield from batch.to_pylist()


def output_bytes(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def publish(out, ledger, summary):
    out.mkdir(mode=0o700, exist_ok=False)
    encoded = output_bytes(ledger)
    summary = summary | {"private_ledger_sha256": sha256(encoded).hexdigest()}
    for name, payload in (("extra-history.private.json", encoded), ("coverage.safe.json", output_bytes(summary))):
        fd = os.open(out / name, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        with os.fdopen(fd, "wb") as target:
            target.write(payload)


def run(args):
    from history_inventory import REGISTRY, trusted_reservations

    require(not args.out.exists() and not args.out.is_symlink(), "history output already exists")
    projections, attempt = [], {}
    unavailable = {
        "hotpot_native_refit_top64": "ordered_prior_case_authority_not_recovered",
        "twowiki_native_forward_167": "opaque_panel_needs_separate_selector_and_hmac_recovery",
        "original_adapter_consumed_windows": "outside_this_projection_requires_separate_exact_replay",
    }
    if args.nq_parquet_dir:
        require(args.nq_manifest_dir is not None, "historical NQ publisher rows require their 13 public anchors")
        _, old, _ = trusted_reservations(args.nq_manifest_dir)
        known = [(args.nq_parquet_dir / n, digest) for n, digest in NQ_SOURCES.items()
                 if (args.nq_parquet_dir / n).is_file()]
        files = [signed_file(path, pin) for path, pin in known]
        pins = [pin for _, pin in known] + [pin for _, pin, _ in REGISTRY.values()]
        source = parquet_rows(files, ["id", "document.title", "document.tokens.token",
                                     "document.tokens.is_html", "question.text", "annotations"])
        projection = nq_rows_projection(source, old, pins)
        if projection.records:
            projections.append(projection)
        else:
            unavailable[NQ_ROLE] = "no_committed_historical_identity_joined"
            attempt[NQ_ROLE] = projection.counts
    else:
        unavailable[NQ_ROLE] = "verified_publisher_projection_not_supplied"
    if args.hotpot_archive_dir:
        bound = {n: signed_json(args.hotpot_archive_dir / n, value) for n, value in HOTPOT_ARCHIVE.items()}
        docs, inputs = bound["data-manifest.json"], bound["retrieval.json"]
        require(docs["retrieval_sha256"] == HOTPOT_ARCHIVE["retrieval.json"]
                and docs["source_sha256"] == list(HOTPOT_PUBLISHER), "historical archive source bindings differ")
        require(len(args.hotpot_publisher) in (0, 2), "supply both pinned publisher files in archived order")
        files = [signed_file(path, pin) for path, pin in zip(args.hotpot_publisher, HOTPOT_PUBLISHER)]
        pins = (*HOTPOT_ARCHIVE.values(), *(HOTPOT_PUBLISHER if files else ()))
        source = parquet_rows(files, ["id", "question", "context", "supporting_facts"])
        projections.append(project_hotpot(inputs, docs, source, pins, {"linked": 96, "unlinked": 96}))
    else:
        require(not args.hotpot_publisher, "historical Hotpot publisher input requires the role archive")
        unavailable[HOTPOT_ROLE] = "verified_role_archive_not_supplied"
    for name, slug in (("twowiki_fit", "twowiki_natural_fit64"),
                       ("musique_held", "musique_natural_held"),
                       ("musique_development", "musique_natural_development")):
        path = getattr(args, name)
        if path:
            pin, size = LOCKED_ROLES[slug]
            rows = signed_json(path, pin)["rows"]
            projections.append(project_passage_role(slug, rows, (pin,), size, require_two_gold=True))
        else:
            unavailable[slug] = "verified_role_archive_not_supplied"
    require(bool(args.generation_fit) == bool(args.musique_zip), "generation history requires both manifests and publisher zip")
    if args.generation_fit:
        generation = signed_json(args.generation_fit, GENERATION_FIT)
        projections.append(recover_musique(args.musique_zip, MUSIQUE_ZIP, generation, GENERATION_FIT))
    else:
        unavailable[GEN_ROLE] = "verified_fit_and_publisher_member_not_supplied"
    if args.evidence_fit:
        projections.append(evidence_fit(signed_json(args.evidence_fit, EVIDENCE_FIT), EVIDENCE_FIT))
    else:
        unavailable[EVIDENCE_ROLE] = "verified_reader_fit_manifest_not_supplied"
    ledger, safe = capsule(projections, unavailable)
    publish(args.out, ledger, safe | {"unsuccessful_projection_attempts": attempt})


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for name in ("nq-manifest-dir", "nq-parquet-dir", "hotpot-archive-dir", "twowiki-fit", "musique-held",
                 "musique-development", "generation-fit", "musique-zip", "evidence-fit"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--hotpot-publisher", action="append", default=[], type=Path)
    parser.add_argument("--out", required=True, type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
