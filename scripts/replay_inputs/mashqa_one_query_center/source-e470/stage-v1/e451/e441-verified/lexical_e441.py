"""Immutable MultiRC per-inventory BM25 over exact source card and question only."""
from argparse import ArgumentParser
from collections import Counter
from io import BytesIO
from math import fsum, log1p
from pathlib import Path
import re

import numpy as np

from custody_e441 import CAP, HERE, LEXICAL, PROTOCOL, SCOPES, E437, handoff, token_metadata
from e424_io import Stop, digest, encode, fresh_owner, need, pin, read_bytes, stable_json, write_new

WORD = re.compile(r"[\w]+", re.UNICODE)


def lexical_scores(question, passages):
    terms = sorted(set(WORD.findall(question.casefold())))
    rows = [Counter(WORD.findall(text.casefold())) for text in passages]
    frequency = Counter(term for term in terms for row in rows if row[term])
    weights = {term: log1p((len(rows) - frequency[term] + .5) / (frequency[term] + .5)) for term in terms}
    lengths = [sum(row.values()) for row in rows]
    average = max(1., fsum(lengths) / len(rows))
    output = []
    for doc, length in zip(rows, lengths, strict=True):
        denominator = .3 + .9 * length / average
        output.append(fsum(weights[t] * 2.2 * doc[t] / (doc[t] + denominator) for t in terms))
    return output


def arrays_from(reader, role, shape):
    need(type(reader) is dict and set(reader) == {"study", "role", "documents"}
         and reader["study"] == E437 and reader["role"] == role
         and type(reader["documents"]) is list and len(reader["documents"]) == shape["documents"],
         "blind-lexical-carrier-envelope")
    offsets, scores, seen = [0], [], set()
    for doc in reader["documents"]:
        need(type(doc) is dict and set(doc) == {"document", "sentences", "questions"}
             and pin(doc["document"]) and doc["document"] not in seen
             and all(type(doc[k]) is list and doc[k]
                     and all(type(t) is str and bool(t.strip()) for t in doc[k])
                     for k in ("sentences", "questions")), "blind-lexical-carrier-row")
        seen.add(doc["document"])
        for q in doc["questions"]:
            scores.extend(lexical_scores(q, doc["sentences"]))
            offsets.append(len(scores))
    need(len(offsets) == shape["questions"] + 1 and len(scores) == shape["candidate_instances"],
         "lexical-source-occurrence-denominator")
    return np.asarray(scores, np.float64), np.asarray(offsets, np.int64)


def lexical(args):
    need(digest((HERE / "PROSPECTIVE_E441.md").read_bytes()) == PROTOCOL, "exact-lexical-prospective")
    source = handoff(args.handoff, args.handoff_sha256)
    t = token_metadata(args.role, args.tokens, args.token_receipt_sha256, source, args.handoff_sha256)
    blind = stable_json(read_bytes(args.blind, t["blind_input_sha256"], 24 * 1024**2))
    scores, index = arrays_from(blind, args.role, source["roles"][args.role])
    with np.load(BytesIO(read_bytes(args.tokens / "tokens.private.npz", t["tokens_sha256"], CAP)),
                 allow_pickle=False) as archive:
        need(archive["candidate_indptr"].dtype == np.int64 and np.array_equal(archive["candidate_indptr"], index),
             "lexical-token-occurrence-coordinate-parity")
    need(np.isfinite(scores).all() and (scores >= 0).all(), "lexical-finite-bm25-range")
    fresh_owner(args.output)
    data = BytesIO()
    np.savez(data, scores=scores, candidate_indptr=index)
    scores_pin = write_new(args.output / "lexical.private.npz", data.getvalue())
    safe = {"study": LEXICAL, "protocol_sha256": PROTOCOL, "role": args.role,
            "source_safe_sha256": args.handoff_sha256, "blind_input_sha256": t["blind_input_sha256"],
            "token_receipt_sha256": args.token_receipt_sha256, "tokens_sha256": t["tokens_sha256"],
            "scores_sha256": scores_pin, "questions": t["questions"], "candidate_instances": t["candidate_instances"],
            "gold_or_model_scores_opened": False, "occurrence_geometry_exact": True,
            "implementation_sha256": digest(Path(__file__).read_bytes())}
    return write_new(args.output / "lexical-receipt.safe.json", encode(safe))


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--role", choices=tuple(SCOPES), required=True)
    for field in ("handoff", "blind", "tokens", "output"):
        p.add_argument("--"+field, type=Path, required=True)
    p.add_argument("--handoff-sha256", required=True)
    p.add_argument("--token-receipt-sha256", required=True)
    try:
        print(lexical(p.parse_args()))
    except (Stop, ValueError, KeyError, TypeError, OverflowError, OSError):
        raise SystemExit("e441-blind-lexical-source-or-custody") from None


if __name__ == "__main__":
    main()
