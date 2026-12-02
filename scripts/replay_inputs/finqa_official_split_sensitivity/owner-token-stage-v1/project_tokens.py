"""Materialize only the authenticated label-blind FinQA numeric carrier."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import stat

import numpy as np
from tokenizers import Tokenizer


HERE = Path(__file__).resolve().parent
EXPECTED_DEV = "b831f786c0a5be0c17d6e93a60bc0a9481c101beef96151e502130129702e873"
SOURCE_LOCK = json.loads((HERE / "E5_LOCK.json").read_text())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def initialize_tokenizer(path):
    require(path.is_file() and digest(path) == SOURCE_LOCK["files"]["tokenizer.json"],
            "pinned E5 tokenizer differs")
    model = Tokenizer.from_file(str(path))
    model.no_truncation()
    model.no_padding()
    require(model.token_to_id("[PAD]") == 0 and model.token_to_id("[CLS]") == 101 and
            model.token_to_id("[SEP]") == 102, "canonical special token IDs differ")
    for prefix in ("query: ", "passage: "):
        require(len(model.encode(prefix, add_special_tokens=False).ids) == 2,
                "E5 role prefix width differs")
    return model


def ragged(sequence):
    offsets = np.zeros(len(sequence) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum([len(row) for row in sequence], dtype=np.int64)
    data = np.fromiter((token for row in sequence for token in row), dtype=np.int32,
                       count=int(offsets[-1]))
    return offsets, data


def project(rows, tokenizer, *, expected_rows, expected_candidates):
    questions, passages = {}, {}
    q_ids, k_ids, types, per_query = [], [], [], [0]
    max_vocab = tokenizer.get_vocab_size()
    for position, row in enumerate(rows):
        require(type(row) is dict and set(row) == {"ordinal", "question", "candidates"}
                and type(row["ordinal"]) is int and row["ordinal"] == position and
                type(row["question"]) is str and row["question"].strip() and
                type(row["candidates"]) is list and bool(row["candidates"]),
                "blind FinQA row geometry differs")
        query = tuple(tokenizer.encode("query: " + row["question"]).ids)
        q_ids.append(questions.setdefault(query, len(questions)))
        for candidate_ordinal, candidate in enumerate(row["candidates"]):
            require(type(candidate) is dict and type(candidate.get("ordinal")) is int
                    and candidate["ordinal"] == candidate_ordinal,
                    "blind FinQA candidate occurrence differs")
            common = {"kind", "ordinal", "zone"}
            kind = candidate.get("kind")
            if kind == "text":
                require(set(candidate) == common | {"text"} and candidate["zone"] in ("pre", "post")
                        and type(candidate["text"]) is str, "blind FinQA text geometry differs")
                literal = candidate["text"]
            else:
                require(kind == "table" and set(candidate) == common |
                        {"author_text", "corner", "columns", "row_label", "cells"}
                        and candidate["zone"] == "table" and all(type(candidate[k]) is str for k in
                        ("author_text", "corner", "row_label"))
                        and all(type(candidate[k]) is list and all(type(v) is str for v in candidate[k])
                                for k in ("columns", "cells")), "blind FinQA typed row geometry differs")
                literal = candidate["author_text"]
            ids = tuple(tokenizer.encode("passage: " + literal).ids)
            k_ids.append(passages.setdefault(ids, len(passages)))
            types.append(1 if candidate["kind"] == "table" else 0)
        per_query.append(len(k_ids))
    require(len(q_ids) == expected_rows and len(k_ids) == expected_candidates,
            "blind FinQA denominator differs")
    for role, entries in (("query",questions), ("passage",passages)):
        prefix=tuple(tokenizer.encode(role+": ",add_special_tokens=False).ids)
        for ids in entries:
            require(4 <= len(ids) <= 8192 and ids[0] == 101 and ids[-1] == 102
                    and ids[1:3] == prefix and all(0 < item < max_vocab for item in ids),
                    "full token envelope, role prefix or special token differs")
    q_offsets, q_tokens = ragged(questions)
    k_offsets, k_tokens = ragged(passages)
    arrays = {
        "query_sequence_indptr": q_offsets, "query_tokens": q_tokens, "query_reference": np.asarray(q_ids,np.int32),
        "candidate_sequence_indptr": k_offsets, "candidate_tokens": k_tokens,
        "candidate_reference": np.asarray(k_ids,np.int32), "candidate_kind": np.asarray(types,np.uint8),
        "candidate_indptr": np.asarray(per_query,np.int64),
    }
    q_roster, k_roster = tuple(questions), tuple(passages)
    note = {"questions":len(q_ids), "candidate_instances":len(k_ids), "unique_query_tokens":len(questions),
            "unique_passage_tokens":len(passages), "query_max_tokens":max(len(i) for i in questions),
            "passage_max_tokens":max(len(i) for i in passages),
            "query_unique_token_total":len(q_tokens), "passage_unique_token_total":len(k_tokens),
             "table_rows":sum(types), "no_truncation":True, "gold_or_model_scores_opened":False,
            "long_query_sequences":sum(len(ids)>512 for ids in questions),
            "long_passage_sequences":sum(len(ids)>512 for ids in passages),
            "long_query_instances":sum(len(q_roster[i])>512 for i in q_ids),
            "long_passage_instances":sum(len(k_roster[i])>512 for i in k_ids)}
    return arrays, note


def read_authenticated_data(projection):
    safe = projection / "source.safe.json"
    require(digest(safe) == EXPECTED_DEV, "development source safe commitment differs")
    state = json.loads(safe.read_bytes())
    require(state["status"] == "complete_development_source_projection"
            and state["source_role"] == "official-development" and state["census"]["questions"] == 883,
            "development source role differs")
    blind = projection / "owner-private" / "blind-wire.jsonl"
    info = blind.stat(follow_symlinks=False)
    require(stat.S_ISREG(info.st_mode) and stat.S_IMODE(info.st_mode) == 0o600 and
            info.st_uid == os.getuid() and digest(blind) == state["artifacts"]["blind-wire.jsonl"],
            "private blind candidate wire differs")
    return blind, state


def main(args):
    source, receipt = read_authenticated_data(args.projection)
    tokenizer = initialize_tokenizer(args.tokenizer)
    with source.open(encoding="utf-8") as handle:
        data, note = project(map(json.loads,handle), tokenizer, expected_rows=883,
                             expected_candidates=receipt["census"]["ordered_candidate_instances"])
    args.output.mkdir(mode=0o700, exist_ok=False)
    file = args.output / "tokens.private.npz"
    with os.fdopen(os.open(file, os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600), "wb") as stream:
        np.savez_compressed(stream, **data)
    result={"study":"kam-finqa-frozen-e5-dev-input-e419-v2","role":"official-development",
            "source_safe_sha256":EXPECTED_DEV,"blind_input_sha256":receipt["artifacts"]["blind-wire.jsonl"],
            "tokenizer_sha256":SOURCE_LOCK["files"]["tokenizer.json"],"encoder_revision":SOURCE_LOCK["revision"],
            "tokens_sha256":digest(file),"long_input_policy_sha256":"38a2b7cca1ca32fe3c9dbdf99386205ad00480fec3c4d590667f8412c7ca05c4",**note}
    safe = args.output / "token-receipt.safe.json"
    safe.write_text(json.dumps(result, sort_keys=True, separators=(",",":"))+"\n")
    print(digest(safe))


if __name__ == "__main__":
    parser=ArgumentParser(description=__doc__)
    for name in ("projection","tokenizer","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    main(parser.parse_args())
