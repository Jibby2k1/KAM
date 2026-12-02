"""Exact lexical-ring and archived E419 input admission."""

from io import BytesIO
from pathlib import Path

import numpy as np

from e424_features import bundle
from e424_io import need, pin, read_bytes, stable_json
from e426_model import stable_ranking


LEX_FIELDS = {"study", "source_safe_sha256", "blind_wire_sha256", "rank_sha256",
              "candidate_instances", "questions", "gold_opened", "implementation_sha256"}
LEX_STUDIES = {"e424-finqa-bm25-blind-v1", "e426-finqa-bm25-blind-v1"}
RANK_KEYS = {"scores", "candidate_indptr", "ranked_ordinals"}


def read_score_arrays(path, expected, arms, dtype, questions, candidates):
    raw = read_bytes(path, expected, 24 * 1024**2)
    with np.load(BytesIO(raw), allow_pickle=False) as data:
        need(len(data.files) == len(RANK_KEYS) and set(data.files) == RANK_KEYS, "e426-rank-npz-fields")
        scores, indptr, ranks = (data[key] for key in ("scores", "candidate_indptr", "ranked_ordinals"))
    need(scores.shape == ranks.shape == (arms, candidates) and scores.dtype == dtype
         and ranks.dtype == np.int32 and indptr.dtype == np.int64 and indptr.shape == (questions + 1,)
         and indptr[0] == 0 and indptr[-1] == candidates and (np.diff(indptr) > 0).all()
         and np.isfinite(scores).all() and np.array_equal(stable_ranking(scores, indptr), ranks),
         "e426-numeric-rank-geometry")
    return scores, indptr, ranks


def read_lexical(path, expected, panel):
    need(path.is_dir() and not path.is_symlink()
         and {item.name for item in path.iterdir()} == {"lexical.safe.json", "lexical-rank.private.npz"},
         "e426-exact-lexical-ring")
    raw = read_bytes(path / "lexical.safe.json", expected, 64 * 1024, private=False)
    receipt = stable_json(raw)
    scope = panel.scope
    candidates = int(panel.offsets[-1])
    expected_fields = LEX_FIELDS | {"role"} if scope.role != "official-development" else LEX_FIELDS
    need(set(receipt) - {"ranking_wall_s"} in (expected_fields, expected_fields | {"role"})
         and receipt["study"] in LEX_STUDIES
         and (receipt.get("role", "official-development") == scope.role)
         and receipt["source_safe_sha256"] == scope.source and receipt["blind_wire_sha256"] == scope.wire
         and receipt["gold_opened"] is False and pin(receipt["implementation_sha256"])
         and type(receipt["questions"]) is int and receipt["questions"] == scope.questions
         and type(receipt["candidate_instances"]) is int and receipt["candidate_instances"] == candidates,
         "e426-lexical-role-or-receipt")
    values, offsets, _ = read_score_arrays(path / "lexical-rank.private.npz", receipt["rank_sha256"],
                                           1, np.float64, scope.questions, candidates)
    need(np.array_equal(panel.offsets, offsets) and (values >= 0.).all(), "e426-same-pool-lexical-coordinate")
    return values[0], {"lexical_receipt_sha256": expected, "lexical_rank_sha256": receipt["rank_sha256"],
                       "lexical_implementation_sha256": receipt["implementation_sha256"]}


def add_role_flags(parser, role, label):
    parser.add_argument(f"--{role}-bundle", type=Path, required=True)
    parser.add_argument(f"--{role}-lexical-dir", type=Path, required=True)
    names = ["token-receipt", "encoding", "lexical"]
    if label:
        names.append("label-receipt")
    for name in names:
        parser.add_argument(f"--{role}-{name}-sha256", required=True)


def read_role(args, flag, scope):
    def value(name):
        return getattr(args, f"{flag}_{name}")
    labels = value("label_receipt_sha256") if scope.components is not None else None
    panel = bundle(value("bundle"), scope, value("token_receipt_sha256"), value("encoding_sha256"), labels)
    lexical, lexical_pins = read_lexical(value("lexical_dir"), value("lexical_sha256"), panel)
    return panel, lexical, lexical_pins
