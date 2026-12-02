"""Owner-local label-blind ContractNLI projector to the unchanged E419 ABI."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import stat

import numpy as np

HERE = Path(__file__).resolve().parent
PROSPECT = "fa1dbcef9256d98c5be035c0f80cf5ec2dea8d616e4a02dc2c7674adeacdced9"
STUDY = "kam-contractnli-e430-centered-span-v1"
TRAIN_STAGE = "kam-contractnli-e430-owner-train-v1"
TRAIN_VERIFIER_STAGE = "kam-contractnli-e430-owner-train-verification-v1"
PRIOR_TRAIN_COUNT = "397b369f6e893d552bc9a3b84b6fa111265d9b707e6e06a5b1c7d7d08887c86b"
E5_LOCK_PIN = "23b011c841d0802e32fe7e07ab23af60b02c6c8556321540ed9ba96eaecb787d"
POLICY = "38a2b7cca1ca32fe3c9dbdf99386205ad00480fec3c4d590667f8412c7ca05c4"
EVAL = {
    "official-development": {
        "role": "dev", "study": "kam-contractnli-fixed-inventory-source-v3", "twins": 24,
        "aggregate": "60e2683b6dd46d61d3e4a1727854cae539a8def16cc7c59a56e59521c4b64f30",
        "verify": "9171d8d24c133f506c3ab265bfe03f3326df3f7d310d4a62b0109bdf418272f1",
    },
    "official-test": {
        "role": "test", "study": "kam-contractnli-fixed-inventory-held-v1", "twins": 64,
        "aggregate": "4cdb237fcb791235b08635539645517410c583a4d30dca7934370cc205b8d4de",
        "verify": "d7e771f058de60691f1ca61394cacef64c3754e232b776954cc3962bc8da1be0",
    },
}
ROLES = (*EVAL, "fit", "tuning")
SECTIONS = ("Previous span:\n", "Target span:\n", "Next span:\n")
CONTEXT = "previous-one-target-next-one-exact-source-v1"


def require(ok, code):
    if not ok:
        raise ValueError(code)


def digest(raw):
    return sha256(raw).hexdigest()


def valid_pin(p):
    return isinstance(p, str) and len(p) == 64 and all(x in "0123456789abcdef" for x in p)


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False,
                       separators=(",", ":")) + "\n").encode()


def parse_json(raw):
    def unique(pairs):
        keys = {}
        for k, v in pairs:
            require(k not in keys, "duplicate_JSON_key")
            keys[k] = v
        return keys
    return json.loads(raw.decode("utf-8"), object_pairs_hook=unique)


def read(path, maximum, pin, private=False):
    require(valid_pin(pin), "external_exact_pin_required")
    info = path.stat(follow_symlinks=False)
    require(stat.S_ISREG(info.st_mode) and info.st_size <= maximum, "source_file_type_or_bound")
    if private:
        require(info.st_uid == os.getuid() and stat.S_IMODE(info.st_mode) == 0o600,
                "source_private_custody")
    with path.open("rb") as f:
        raw = f.read(maximum+1)
    require(len(raw) <= maximum and digest(raw) == pin, "source_bytes_changed")
    return raw


def write(path, raw):
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(raw)


def provenance():
    read(HERE / "PROSPECTIVE_E430.md", 20_000, PROSPECT)
    read(HERE / "e419" / "LONG_INPUT_POLICY.md", 20_000, POLICY)
    read(HERE / "RANKER_PROSPECT.safe.md", 20_000, "a3f95b69267c009c918509b4844df0cff5b52d147de64aa4dd3d4e99fe0a47b9")
    return parse_json(read(HERE / "e419" / "E5_LOCK.json", 20_000, E5_LOCK_PIN))


def initialize_tokenizer(path, assets):
    from tokenizers import Tokenizer

    read(path, 10_000_000, assets["files"]["tokenizer.json"])
    tok = Tokenizer.from_file(str(path))
    tok.no_truncation()
    tok.no_padding()
    require(tok.token_to_id("[PAD]") == 0 and tok.token_to_id("[CLS]") == 101
            and tok.token_to_id("[SEP]") == 102 and tok.get_vocab_size() == 30522,
            "frozen_E5_special_token_geometry")
    return tok


def verify_eval_receipts(role, aggregate_path, verifier_path):
    target = EVAL[role]
    agg = parse_json(read(aggregate_path, 128_000, target["aggregate"]))
    verifier = parse_json(read(verifier_path, 32_000, target["verify"]))
    require(agg["study"] == verifier["study"] == target["study"]
            and agg["role"] == verifier["role"] == target["role"] and agg["status"] == "admitted"
            and agg["protocol_sha256"] == verifier["protocol_sha256"]
            and agg["selected_rows"] == verifier["rows"] == target["twins"]
            and verifier["aggregate_sha256"] == target["aggregate"]
            and verifier["independent_source_projection_exact"] is True
            and agg["carrier_sha256"] == verifier["carrier_sha256"]
            and agg["owner_key_sha256"] == verifier["owner_key_sha256"], "exact_native_source_envelope")
    return agg


def load_blind(role, source, verifier, training_pin, training_verifier_pin=None):
    if role in EVAL:
        require(verifier is not None and training_pin is None and training_verifier_pin is None, "native_independent_verifier_required")
        target = EVAL[role]
        a = verify_eval_receipts(role, source/"aggregate.safe.json", verifier)
        raw = read(source/"reader.private.json", 48_000_000, a["carrier_sha256"], private=True)
        envelope = parse_json(raw)
        require(set(envelope) == {"study","protocol_sha256","role","rows"}
                and envelope["study"] == a["study"] and envelope["role"] == a["role"]
                and envelope["protocol_sha256"] == a["protocol_sha256"], "native_carrier_identity")
        nrows, histogram = 2*a["selected_rows"], a["selected_candidate_count_histogram"]
        total = 2*sum(int(k)*n for k,n in histogram.items())
        require(len(envelope["rows"]) == target["twins"]
                and all(len(d["hypotheses"]) == 2 for d in envelope["rows"]), "exact_blind_twin_count")
        return envelope["rows"], nrows, total, a["carrier_sha256"], target["aggregate"], target["verify"]

    require(role in ("fit","tuning") and verifier is not None and valid_pin(training_pin)
            and valid_pin(training_verifier_pin), "exact_owner_training_seal_and_verifier_required")
    seal = parse_json(read(source/"train-source.safe.json", 128_000, training_pin))
    require(seal["study"] == TRAIN_STAGE and seal["protocol_sha256"] == PROSPECT
            and seal["total_native_entailment_queries"] == 3530 and seal["cross_role_document_edges"] == 0
            and seal["fit"]["components"] >= 120 and seal["tuning"]["components"] >= 40,
            "train_source_seal_scope")
    certified = parse_json(read(verifier, 128_000, training_verifier_pin))
    require(certified["study"] == TRAIN_VERIFIER_STAGE and certified["protocol_sha256"] == PROSPECT
            and certified["train_source_sha256"] == training_pin
            and certified["prior_training_count_verifier_sha256"] == PRIOR_TRAIN_COUNT
            and seal["prior_training_count_verifier_sha256"] == PRIOR_TRAIN_COUNT
            and certified["official_train_sha256"] == seal["official_train_sha256"]
            and certified["independent_source_projection_exact"] is True
            and certified["roles"] == {r: {k:seal[r][k] for k in
                  ("questions","candidate_instances","components","reader_sha256","owner_support_sha256")}
                  for r in ("fit","tuning")}, "train_independent_verifier_identity")
    spec = seal[role]
    raw = read(source/f"{role}-reader.private.json", 48_000_000, spec["reader_sha256"], private=True)
    envelope = parse_json(raw)
    require(set(envelope) == {"study","protocol_sha256","role","rows"}
            and envelope["study"] == TRAIN_STAGE and envelope["role"] == role
            and envelope["protocol_sha256"] == PROSPECT, "train_blind_carrier_identity")
    return envelope["rows"], spec["questions"], spec["candidate_instances"], spec["reader_sha256"], training_pin, training_verifier_pin


def validate_document(doc):
    require(type(doc) is dict and set(doc) == {"row","text","spans","hypotheses"}
            and valid_pin(doc["row"]) and type(doc["text"]) is str and doc["text"].strip()
            and type(doc["spans"]) is list and len(doc["spans"]) > 0
            and type(doc["hypotheses"]) is list and len(doc["hypotheses"]) > 0
            and all(type(q) is str and q.strip() for q in doc["hypotheses"]), "blind_document_schema")
    previous = 0
    for interval in doc["spans"]:
        require(type(interval) is list and len(interval) == 2 and all(type(i) is int for i in interval)
                and previous <= interval[0] < interval[1] <= len(doc["text"]), "author_span_offsets")
        previous = interval[1]


def render_candidate(text, spans, index):
    parts, placements, cursor = [], [], 0
    for label, ordinal in zip(SECTIONS, (index-1,index,index+1), strict=True):
        parts.append(label)
        cursor += len(label)
        if 0 <= ordinal < len(spans):
            start, stop = spans[ordinal]
            part = text[start:stop]
            placements.append({"ordinal":ordinal,"source":[start,stop],
                               "rendered":[cursor,cursor+len(part)]})
            parts.append(part)
            cursor += len(part)
        else:
            placements.append(None)
        parts.append("\n")
        cursor += 1
    return "".join(parts), placements


def ragged(rows):
    starts = np.zeros(len(rows)+1, dtype=np.int64)
    starts[1:] = np.cumsum([len(s) for s in rows], dtype=np.int64)
    tokens = np.fromiter((i for s in rows for i in s), dtype=np.int32, count=int(starts[-1]))
    return starts, tokens


def project(rows, tokenizer, expected_questions, expected_candidates):
    prefix_ids = {mode: tuple(tokenizer.encode(f"{mode}: ", add_special_tokens=False).ids)
                  for mode in ("query","passage")}
    require(all(len(i) == 2 for i in prefix_ids.values()), "E419_prefix_width")
    rosters = {"query": {}, "passage": {}}
    caches = {"query": {}, "passage": {}}

    def reference(mode, literal):
        cache = caches[mode]
        if literal not in cache:
            ids = tuple(tokenizer.encode(f"{mode}: "+literal).ids)
            require(4 <= len(ids) <= 8192 and ids[0] == 101 and ids[-1] == 102
                    and ids[1:3] == prefix_ids[mode] and all(type(i) is int and 0 < i < 30522 for i in ids),
                    "E419_input_token_capacity")
            roster = rosters[mode]
            cache[literal] = roster.setdefault(ids, len(roster))
        return cache[literal]

    qrefs, krefs, qbound, offsets, seen = [], [], [0], [], set()
    whitespace, whitespace_occurrences = 0, 0
    for doc in rows:
        validate_document(doc)
        require(doc["row"] not in seen, "duplicate_opaque_source_document")
        seen.add(doc["row"])
        doc_refs, mappings = [], []
        text, spans = doc["text"], doc["spans"]
        for ordinal, (a,b) in enumerate(spans):
            literal, placements = render_candidate(text, spans, ordinal)
            for p in placements:
                if p is not None:
                    i,j = p["source"]
                    x,y = p["rendered"]
                    require(literal[x:y] == text[i:j], "literal_source_slice_roundtrip")
            whitespace += not text[a:b].strip()
            whitespace_occurrences += len(doc["hypotheses"]) * (not text[a:b].strip())
            doc_refs.append(reference("passage", literal))
            mappings.append(placements)
        offsets.append({"row":doc["row"],"first_query_ordinal":len(qrefs),
                        "query_count":len(doc["hypotheses"]),"spans":mappings})
        for h in doc["hypotheses"]:
            qrefs.append(reference("query", h))
            krefs.extend(doc_refs)
            qbound.append(len(krefs))
    require(len(qrefs) == expected_questions and len(krefs) == expected_candidates,
            "exact_source_occurrence_denominator")
    queries, candidates = tuple(rosters["query"]), tuple(rosters["passage"])
    qs, qt = ragged(queries)
    ks, kt = ragged(candidates)
    arrays = {
        "query_sequence_indptr":qs, "query_tokens":qt, "query_reference":np.asarray(qrefs,np.int32),
        "candidate_sequence_indptr":ks, "candidate_tokens":kt, "candidate_reference":np.asarray(krefs,np.int32),
        "candidate_kind":np.zeros(len(krefs),np.uint8), "candidate_indptr":np.asarray(qbound,np.int64),
    }
    note = {"questions":len(qrefs), "candidate_instances":len(krefs), "unique_query_tokens":len(queries),
            "unique_passage_tokens":len(candidates), "query_max_tokens":max(map(len,queries)),
            "passage_max_tokens":max(map(len,candidates)), "query_unique_token_total":len(qt),
            "passage_unique_token_total":len(kt), "table_rows":0, "no_truncation":True,
            "gold_or_model_scores_opened":False,
            "long_query_sequences":sum(len(i)>512 for i in queries),
            "long_passage_sequences":sum(len(i)>512 for i in candidates),
            "long_query_instances":sum(len(queries[i])>512 for i in qrefs),
            "long_passage_instances":sum(len(candidates[i])>512 for i in krefs),
            "source_documents":len(seen), "whitespace_only_native_spans":whitespace,
            "whitespace_only_span_occurrences_retained":whitespace_occurrences}
    return arrays, note, offsets


def emit(output, role, tokenizer, assets, blind):
    docs, questions, candidates, carrier_pin, source_pin, verifier = blind
    arrays, note, offsets = project(docs, tokenizer, questions, candidates)
    output.mkdir(mode=0o700)
    path = output/"tokens.private.npz"
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd,"wb") as f:
        np.savez_compressed(f, **arrays)
    offset_raw = json_bytes({"study":STUDY,"context_policy":CONTEXT,"role":role,"docs":offsets})
    write(output/"offsets.owner-private.json", offset_raw)
    receipt = {"study":STUDY,"protocol_sha256":PROSPECT,"role":role,"context_policy":CONTEXT,
               "source_safe_sha256":source_pin,"source_verifier_sha256":verifier,
               "blind_input_sha256":carrier_pin,"tokenizer_sha256":assets["files"]["tokenizer.json"],
               "encoder_revision":assets["revision"],"tokens_sha256":digest(path.read_bytes()),
               "long_input_policy_sha256":POLICY,"owner_offset_geometry_sha256":digest(offset_raw),**note}
    write(output/"token-receipt.safe.json",json_bytes(receipt))
    return receipt


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--role", choices=ROLES, required=True)
    for name in ("source","tokenizer","output","verifier"):
        cli.add_argument("--"+name,type=Path,required=name!="verifier")
    cli.add_argument("--training-source-sha256")
    cli.add_argument("--training-verifier-sha256")
    args = cli.parse_args()
    assets = provenance()
    blind = load_blind(args.role, args.source, args.verifier, args.training_source_sha256, args.training_verifier_sha256)
    out = emit(args.output,args.role,initialize_tokenizer(args.tokenizer,assets),assets,blind)
    print(digest(json_bytes(out)))


if __name__ == "__main__":
    main()
