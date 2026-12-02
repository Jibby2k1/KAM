"""Authenticate blind E430 release and reduce the exact native twin labels owner-locally."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path
import re
import stat

import numpy as np

import metrics_e430 as metric


STUDY = "kam-contractnli-owner-twin-grade-e430-v1"
RANK_STUDY = "kam-contractnli-frozen-ranker-e430-v1"
TOKEN_STUDY = "kam-contractnli-e430-centered-span-v1"
TOKEN_PROTOCOL = "fa1dbcef9256d98c5be035c0f80cf5ec2dea8d616e4a02dc2c7674adeacdced9"
RANK_PROTOCOL = "a3f95b69267c009c918509b4844df0cff5b52d147de64aa4dd3d4e99fe0a47b9"
E5_REVISION = "ffb93f3bd4047442299a41ebb6fa998a38507c52"
E5_TOKENIZER = "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66"
E5_POLICY = "38a2b7cca1ca32fe3c9dbdf99386205ad00480fec3c4d590667f8412c7ca05c4"
CONTEXT = "previous-one-target-next-one-exact-source-v1"
HYPOTHESES = {f"nda-{i}" for i in (1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 15, 16, 17, 18, 19, 20)}
SOURCE = {
    "dev": {"prefix": "official-development", "twins": 24, "template_pairs": 20, "qualified": 59,
            "publisher": 61, "study": "kam-contractnli-fixed-inventory-source-v3",
            "protocol": "4dd4306a4d18fd5692541280483473c70d947607e135ca96cc37be6cbc8fbb70",
            "aggregate": "60e2683b6dd46d61d3e4a1727854cae539a8def16cc7c59a56e59521c4b64f30",
            "verifier": "9171d8d24c133f506c3ab265bfe03f3326df3f7d310d4a62b0109bdf418272f1"},
    "test": {"prefix": "official-test", "twins": 64, "template_pairs": 46, "qualified": 111,
             "publisher": 123, "study": "kam-contractnli-fixed-inventory-held-v1",
             "protocol": "cf63ab00d963b3148298b4ca1252fc12551d83bb001a5a148741be4f0ada337e",
             "aggregate": "4cdb237fcb791235b08635539645517410c583a4d30dca7934370cc205b8d4de",
             "verifier": "d7e771f058de60691f1ca61394cacef64c3754e232b776954cc3962bc8da1be0"},
}
RELEASE_FIELDS = {"study", "protocol_sha256", "stage_sha256", "role", "rows", "candidates",
                  "source_safe_sha256", "selection_sha256", "blind_artifacts", "arms", "ranking_sha256",
                  "native_gold_opened", "device_type", "rank_application_s"}
BLIND_FIELDS = {"token_receipt_sha256", "encoding_receipt_sha256", "lexical_receipt_sha256", "features_sha256",
                "tokens_sha256", "lexical_scores_sha256", "source_safe_sha256", "blind_input_sha256"}
TOKEN_FIELDS = {"query_sequence_indptr", "query_tokens", "query_reference", "candidate_sequence_indptr",
                "candidate_tokens", "candidate_reference", "candidate_kind", "candidate_indptr"}
SOURCE_VERIFIER_FIELDS = {"study", "protocol_sha256", "role", "rows", "aggregate_sha256", "carrier_sha256",
                          "owner_key_sha256", "independent_source_projection_exact"}
PINS = re.compile(r"[a-f0-9]{64}\Z")
MAX_BINARY = 256 * 1024**2
HERE = Path(__file__).resolve().parent
need = metric.need


def digest(raw):
    return sha256(raw).hexdigest()


def is_pin(value):
    return type(value) is str and PINS.fullmatch(value) is not None


def stable_json(raw):
    def unique(items):
        result = {}
        for key, value in items:
            need(key not in result, "duplicate-json-field")
            result[key] = value
        return result

    def nonfinite(_):
        raise ValueError("nonfinite-json-value")

    return json.loads(raw, object_pairs_hook=unique, parse_constant=nonfinite)


def read(path, pin, maximum, private=False):
    need(is_pin(pin) and path.is_absolute() and path.parent == path.parent.resolve(),
         "authorized-input-pin-or-path")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as f:
        fs = os.fstat(f.fileno())
        need(stat.S_ISREG(fs.st_mode) and 0 < fs.st_size <= maximum, "input-file-custody")
        if private:
            need(fs.st_uid == os.geteuid() and stat.S_IMODE(fs.st_mode) == 0o600, "owner-file-custody")
        raw = f.read(maximum + 1)
    need(len(raw) == fs.st_size and digest(raw) == pin, "input-digest-or-width")
    return raw


def read_doc(path, pin, maximum=2 * 1024**2, private=False):
    value = stable_json(read(path, pin, maximum, private=private))
    need(type(value) is dict, "json-envelope-not-mapping")
    return value


def verify_source(spec, role, source, verifier):
    need(type(source) is dict and type(verifier) is dict and set(verifier) == SOURCE_VERIFIER_FIELDS
         and source["study"] == verifier["study"] == spec["study"]
         and source["role"] == verifier["role"] == role
         and source["protocol_sha256"] == verifier["protocol_sha256"] == spec["protocol"]
         and source["status"] == "admitted"
         and source["selected_rows"] == source["required_rows"] == verifier["rows"] == spec["twins"]
         and source["qualifying_components"] == spec["qualified"]
         and source["publisher_role_documents"] == spec["publisher"]
         and source["selected_distinct_template_pairs"] == spec["template_pairs"]
         and verifier["aggregate_sha256"] == spec["aggregate"]
         and verifier["independent_source_projection_exact"] is True
         and all(is_pin(source[k]) and verifier[k] == source[k] for k in ("carrier_sha256", "owner_key_sha256"))
         and source["development_components_joined_by_held_graph"] == 0, "joint-exact-source-provenance")
    widths = source["selected_candidate_count_histogram"]
    union = source["selected_support_union_count_histogram"]
    for histogram in (widths, union):
        need(type(histogram) is dict and histogram
             and all(type(k) is str and k.isascii() and k.isdecimal() and k == str(int(k))
                     and 0 < int(k) <= 4096 and type(v) is int and v > 0 for k, v in histogram.items())
             and sum(histogram.values()) == spec["twins"], "safe-source-histogram")
    return 2 * sum(int(k) * v for k, v in widths.items())


def verify_release(r, selection, stage_pin, selection_pin, spec, source, expected_candidates):
    need(type(r) is dict and set(r) == RELEASE_FIELDS and r["study"] == RANK_STUDY
         and r["protocol_sha256"] == RANK_PROTOCOL and r["stage_sha256"] == stage_pin
         and r["role"] == spec["prefix"] and type(r["rows"]) is type(r["candidates"]) is int
         and r["rows"] == 2 * spec["twins"] and r["candidates"] == expected_candidates
         and r["source_safe_sha256"] == spec["aggregate"] and r["selection_sha256"] == selection_pin
         and r["arms"] == metric.ARMS and r["native_gold_opened"] is False and is_pin(r["ranking_sha256"])
         and r["device_type"] in ("cpu", "cuda") and type(r["rank_application_s"]) in (float, int)
         and math.isfinite(r["rank_application_s"]) and r["rank_application_s"] > 0, "blind-rank-release")
    b = r["blind_artifacts"]
    need(type(b) is dict and set(b) == BLIND_FIELDS and all(is_pin(v) for v in b.values())
         and b["blind_input_sha256"] == source["carrier_sha256"]
         and b["source_safe_sha256"] == spec["aggregate"], "blind-rank-artifact-commitments")
    need(selection["study"] == RANK_STUDY and selection["protocol_sha256"] == RANK_PROTOCOL
         and selection["stage_sha256"] == stage_pin
         and selection["native_development_or_test_opened"] is False
         and selection["device_type"] in ("cpu", "cuda")
         and selection["choices"]["true"] == selection["choices"]["permuted"]
         and len(selection["tuning_grid"]) == 135, "sealed-training-only-selection")
    states = selection["checkpoints"]
    expected = metric.ARMS[len(metric.PLAIN):]
    need(type(states) is list and len(states) == len(expected), "sealed-selection-roster")
    for st, arm in zip(states, expected, strict=True):
        need(set(st) == {"arm", "seed", "filename", "sha256"} and all(st[k] == v for k, v in arm.items())
             and st["filename"] == f'{arm["arm"]}-{arm["seed"]}.npz' and is_pin(st["sha256"]),
             "sealed-selection-state-identity")


def load_ranks(raw, questions, candidates):
    with np.load(BytesIO(raw), allow_pickle=False) as z:
        need(len(z.files) == 3 and set(z.files) == {"scores", "candidate_indptr", "ranked_ordinals"},
             "sealed-rank-array-names")
        scores, offsets, ranks = (z[k] for k in ("scores", "candidate_indptr", "ranked_ordinals"))
    need(scores.shape == ranks.shape == (len(metric.ARMS), candidates) and
         scores.dtype == np.float64 and ranks.dtype == np.int32 and offsets.dtype == np.int64
         and offsets.shape == (questions + 1,) and offsets[0] == 0 and offsets[-1] == candidates
         and (np.diff(offsets) > 0).all() and np.isfinite(scores).all(), "sealed-rank-array-geometry")
    need(np.array_equal(metric.exact_ranks(scores, offsets), ranks), "sealed-rank-stable-replay")
    metric.check_query_blind(scores, offsets, metric.roster_indices()["query_blind"])
    return scores, offsets, ranks


def verify_token_receipt(token, spec, source, rank):
    blind = rank["blind_artifacts"]
    fields = ("questions", "candidate_instances", "source_documents", "unique_query_tokens", "unique_passage_tokens")
    need(token["study"] == TOKEN_STUDY and token["role"] == spec["prefix"]
         and token["context_policy"] == CONTEXT and token["protocol_sha256"] == TOKEN_PROTOCOL
         and token["encoder_revision"] == E5_REVISION and token["tokenizer_sha256"] == E5_TOKENIZER
         and token["long_input_policy_sha256"] == E5_POLICY
         and token["source_safe_sha256"] == spec["aggregate"]
         and token["source_verifier_sha256"] == spec["verifier"]
         and token["blind_input_sha256"] == source["carrier_sha256"]
         and token["tokens_sha256"] == blind["tokens_sha256"]
         and token["gold_or_model_scores_opened"] is False and token["no_truncation"] is True
         and all(type(token[k]) is int for k in fields)
         and token["questions"] == rank["rows"] and token["candidate_instances"] == rank["candidates"]
         and token["source_documents"] == spec["twins"] and token["table_rows"] == 0
         and 1 <= token["unique_query_tokens"] <= 17
         and 1 <= token["unique_passage_tokens"] <= rank["candidates"]
         and is_pin(token["owner_offset_geometry_sha256"]), "held-token-source-binding")


def verify_references(raw, token, offsets):
    qn, pn = token["unique_query_tokens"], token["unique_passage_tokens"]
    with np.load(BytesIO(raw), allow_pickle=False) as z:
        need(len(z.files) == len(TOKEN_FIELDS) and set(z.files) == TOKEN_FIELDS, "blind-token-array-roster")
        arrays = {n: z[n] for n in TOKEN_FIELDS}
    need(arrays["candidate_indptr"].dtype == np.int64
         and np.array_equal(arrays["candidate_indptr"], offsets), "rank-and-token-position-parity")
    for name, size, max_ref in (("query", len(offsets) - 1, qn), ("candidate", int(offsets[-1]), pn)):
        references = arrays[f"{name}_reference"]
        starts, literals = arrays[f"{name}_sequence_indptr"], arrays[f"{name}_tokens"]
        need(references.dtype == np.int32 and references.shape == (size,)
             and references.min() == 0 and references.max() == max_ref - 1
             and len(np.unique(references)) == max_ref and starts.dtype == np.int64
             and starts.shape == (max_ref + 1,) and starts[0] == 0 and starts[-1] == len(literals)
             and ((np.diff(starts) >= 4) & (np.diff(starts) <= 8192)).all()
             and literals.dtype == np.int32 and literals.ndim == 1
             and (literals > 0).all() and (literals < 30522).all()
             and np.all(literals[starts[:-1]] == 101) and np.all(literals[starts[1:] - 1] == 102),
             "blind-unique-token-geometry")
    kinds = arrays["candidate_kind"]
    need(kinds.shape == (int(offsets[-1]),) and kinds.dtype == np.uint8 and not kinds.any(),
         "blind-publisher-span-type")
    qref, kref = arrays["query_reference"], arrays["candidate_reference"]
    for r in range(0, len(qref), 2):
        a, b, c = offsets[r:r + 3]
        need(qref[r] != qref[r + 1] and np.array_equal(kref[a:b], kref[b:c]),
             "twin-exact-full-candidate-reference-order")


def verify_row_coordinates(meta, spec, source, offsets):
    need(type(meta) is dict and set(meta) == {"study", "context_policy", "role", "docs"}
         and meta["study"] == TOKEN_STUDY and meta["context_policy"] == CONTEXT
         and meta["role"] == spec["prefix"] and type(meta["docs"]) is list
         and len(meta["docs"]) == spec["twins"], "owner-offset-map-envelope")
    widths, seen, ordered_ids = Counter(), set(), []
    for i, doc in enumerate(meta["docs"]):
        widths_i = int(offsets[2 * i + 1] - offsets[2 * i])
        need(type(doc) is dict and set(doc) == {"row", "first_query_ordinal", "query_count", "spans"}
             and is_pin(doc["row"]) and doc["row"] not in seen and type(doc["first_query_ordinal"]) is int
             and doc["first_query_ordinal"] == 2 * i and doc["query_count"] == 2
             and type(doc["spans"]) is list and len(doc["spans"]) == widths_i,
             "owner-offset-map-row-order")
        widths[str(widths_i)] += 1
        seen.add(doc["row"])
        ordered_ids.append(doc["row"])
    need(widths == source["selected_candidate_count_histogram"], "owner-offset-source-width-census")
    return ordered_ids


def verify_key(key, spec, source, row_ids, offsets):
    need(type(key) is dict and set(key) == {"study", "protocol_sha256", "role", "carrier_sha256", "rows"}
         and key["study"] == source["study"] and key["protocol_sha256"] == source["protocol_sha256"]
         and key["role"] == source["role"] and key["carrier_sha256"] == source["carrier_sha256"]
         and type(key["rows"]) is list and len(key["rows"]) == spec["twins"],
         "owner-key-bound-to-source")
    templates, ids, families, unions = set(), set(), set(), Counter()
    twins = []
    for i, (row, blind_id) in enumerate(zip(key["rows"], row_ids, strict=True)):
        need(type(row) is dict and set(row) == {"row", "author_document_id", "family", "gold"}
             and row["row"] == blind_id and type(row["author_document_id"]) is int and row["author_document_id"] >= 0
             and row["author_document_id"] not in ids and is_pin(row["family"]) and row["family"] not in families
             and type(row["gold"]) is list and len(row["gold"]) == 2, "owner-key-family-or-inventory-join")
        ids.add(row["author_document_id"])
        families.add(row["family"])
        gathered, hypothesis_ids = [], []
        for j, gold in enumerate(row["gold"]):
            width = offsets[2 * i + j + 1] - offsets[2 * i + j]
            need(type(gold) is dict and set(gold) == {"hypothesis_id", "choice", "spans"}
                 and gold["hypothesis_id"] in HYPOTHESES and gold["choice"] == "Entailment"
                 and type(gold["spans"]) is list and bool(gold["spans"])
                 and all(type(s) is int and 0 <= s < width for s in gold["spans"])
                 and gold["spans"] == sorted(set(gold["spans"])), "owner-publisher-gold-ordinal")
            gathered.append(tuple(gold["spans"]))
            hypothesis_ids.append(gold["hypothesis_id"])
        a, b = map(set, gathered)
        need(hypothesis_ids[0] != hypothesis_ids[1] and a - b and b - a, "exact-native-twin-exclusivity")
        templates.add(tuple(sorted(hypothesis_ids)))
        twins.append(metric.Twin(*gathered, row["family"]))
        unions[str(len(a | b))] += 1
    need(len(templates) == spec["template_pairs"] and unions == source["selected_support_union_count_histogram"],
         "owner-key-safe-histogram")
    return twins


def write_output(path, value):
    need(path.is_absolute() and path.parent == path.parent.resolve(), "output-path")
    encoded = (json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(encoded)
        f.flush()
        os.fsync(f.fileno())
    return digest(encoded)


def owner(args):
    spec = SOURCE[args.role]
    need(all(is_pin(p) for p in (args.stage_sha256, args.rank_sha256, args.selection_sha256)),
         "exact-ranking-receipts-required")
    source = read_doc(args.source_aggregate, spec["aggregate"], 128_000)
    verify = read_doc(args.source_verifier, spec["verifier"], 32_000)
    candidates = verify_source(spec, args.role, source, verify)
    rank = read_doc(args.rank_receipt, args.rank_sha256, private=True)
    selection = read_doc(args.selection, args.selection_sha256, private=True)
    verify_release(rank, selection, args.stage_sha256, args.selection_sha256, spec, source, candidates)

    scores, offsets, ranks = load_ranks(read(args.rank_data, rank["ranking_sha256"], MAX_BINARY, private=True),
                                        rank["rows"], rank["candidates"])
    token = read_doc(args.token_receipt, rank["blind_artifacts"]["token_receipt_sha256"], private=True)
    verify_token_receipt(token, spec, source, rank)
    verify_references(read(args.tokens, token["tokens_sha256"], MAX_BINARY, private=True), token, offsets)
    docs = read_doc(args.owner_offsets, token["owner_offset_geometry_sha256"], 48_000_000, private=True)
    row_ids = verify_row_coordinates(docs, spec, source, offsets)
    # The only opening of assessment gold happens after source, complete ranks and blind join checks.
    key = read_doc(args.owner_key, source["owner_key_sha256"], 8_000_000, private=True)
    twins = verify_key(key, spec, source, row_ids, offsets)
    result = metric.grade(scores, offsets, ranks, twins, args.role)
    return write_output(args.output, {"study": STUDY, "rank_protocol_sha256": RANK_PROTOCOL,
        "grader_prospective_sha256": digest((HERE / "PROSPECTIVE_GRADE_E430.md").read_bytes()),
        "grader_source_sha256": digest(Path(__file__).read_bytes()),
        "grader_metrics_sha256": digest(Path(metric.__file__).read_bytes()),
        "rank_sha256": args.rank_sha256, "selection_sha256": args.selection_sha256,
        "ranker_stage_sha256": args.stage_sha256, "source_aggregate_sha256": spec["aggregate"],
        "source_verifier_sha256": spec["verifier"], "role": args.role,
        "safe_aggregate_only": True, "reader_carrier_or_external_native_files_opened": False,
        "owner_key_opened_only_after_blind_release": True, "metrics": result})


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--role", choices=tuple(SOURCE), required=True)
    for name in ("source-aggregate", "source-verifier", "rank-receipt", "rank-data", "selection",
                 "token-receipt", "tokens", "owner-offsets", "owner-key", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    for name in ("stage-sha256", "rank-sha256", "selection-sha256"):
        p.add_argument("--" + name, required=True)
    try:
        print(owner(p.parse_args()))
    except (KeyError, ValueError, TypeError, OSError, OverflowError):
        raise SystemExit("e430-owner-grade-source-rank-or-custody") from None


if __name__ == "__main__":
    main()
