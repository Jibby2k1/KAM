"""Immutable E431 source, ancestor and blind numeric admission constants."""

from io import BytesIO
from pathlib import Path
import stat

import numpy as np

from e424_features import (BASE_FILES, CAP_BYTES, E419_ENCODE_STUDY, E419_LONG_POLICY, E419_REVISION,
                           E419_TOKENIZER, Corpus, Scope, feature_arrays, lexical_arrays)
from e424_io import need, pin, read_bytes, stage_lock, stable_json
from e426_model import stable_ranking

HERE = Path(__file__).resolve().parent
MANIFEST = "E431_STAGE.sha256"
FILES = {"PROSPECTIVE_E431.md", "E424_STAGE.sha256", "E426_STAGE.sha256", "E428_STAGE.sha256",
         "E428_DRIVER.sha256", "e431_io.py", "rank_e431.py", "grade_e431.py", "fixture_e431.py",
         "metrics_e428.py", "GENERATED_E431.safe.json", "HANDOFF_E431.md", "e424_io.py", "e424_features.py",
         "e424_owner_source.py", "e426_model.py", "export_finqa_role_labels.py"}
PROTOCOL = "754422313d1685f9f6e6dcdaf6f5abaaeb540d83eb44eba19c32831d32fe295c"
SOURCE = "7f3b5dfc9a0ca8f96cd4b89cbde29c7043926460dff66663959b452d7c0da7e1"
WIRE = "6d05edf0f2921104c3ea01a5fa8d575c45f6d95aaf7e2c91e6113d44a4146876"
TOKEN = "b25d8538b9cfb31d4bde5e3499f7a96fe8fc9de0322ba77973eb700745101f3c"
LEXICAL = "c3e172456a313f089c0421e7cc6f24a5d827ff053e3eacfbe0c5c512d3ceed7e"
E424_SELECTION = "3c377d4a8db899e66548878c9b0067ca5fa186e5fbda5f73359c0fe0a7d593d8"
E426_SELECTION = "6317cc1bbdffb3c9b46075d23fe81aa4f58a927e245b6af61a1efdd2190978dd"
E428_SELECTION = "766eb026797020eab1e8f96a82b535e8e5e034b9f9f5f16b5f85bd773015f399"
E424_STAGE = "55e120d3d8e28044fb56ebd636bf0a0e2504e650a1535d3e1a77c66cf6fcda2d"
E426_STAGE = "2e76abd5c88baefa976a0024f360218bc6619636bb16f1834ab1121683506e3f"
E428_STAGE = "170c9cfc19cdc75a97f4dcc0e5b37586aedc5ca658164ebb69ce6539298719df"
E428_DRIVER = "a8362b0a49d81bf4b8aa170aef3d9f3e38b8cc7def8bae3a64508f0b7ee37740"
SEEDS = (424013, 424031, 424043, 424057, 424069)
METHODS_FIXED = ("frozen_cosine", "bm25", "supervised_blend")
METHODS_FIT = ("e424_true", "e428_nll", "e428_genuine", "e428_background")
METHODS = (*METHODS_FIXED, *METHODS_FIT)
RANK_STUDY = "kam-finqa-official-test-sensitivity-rank-e431-v1"
TOK_STUDY = "kam-finqa-frozen-e5-test-input-e431-v1"
LEX_STUDY = "e431-finqa-official-test-bm25-blind-v1"
ARR_KEYS = {"scores", "ranked_ordinals", "candidate_indptr"}
SCOPE = Scope("official-test", SOURCE, WIRE, 1147, None, candidates=35862)
SOURCE_PINS = {"token_receipt_sha256", "encoding_receipt_sha256", "tokens_sha256", "features_sha256",
               "source_safe_sha256", "blind_input_sha256"}
LEX_PINS = {"lexical_receipt_sha256", "lexical_rank_sha256", "lexical_implementation_sha256"}
RANK_KEYS = SOURCE_PINS | LEX_PINS | {"study", "role", "protocol_sha256", "stage_sha256", "parents",
                                    "runtime", "rows", "candidates", "arms", "ranking_sha256",
                                    "native_gold_opened", "baseline_same_backend_bits_exact",
                                    "parameter_refit_performed", "native_score_dtypes_promoted_losslessly", "ranked_ordinals_are_local"}
BASE_IDS = {"e424_selection_sha256": E424_SELECTION, "e428_selection_sha256": E428_SELECTION,
            "e426_selection_sha256": E426_SELECTION}
KNOWN = {"E424_STAGE.sha256": E424_STAGE, "E426_STAGE.sha256": E426_STAGE, "E428_STAGE.sha256": E428_STAGE,
         "E428_DRIVER.sha256": E428_DRIVER}


def axes(seeds=SEEDS):
    return [(arm, 0) for arm in METHODS_FIXED] + [(arm, seed) for arm in METHODS_FIT for seed in seeds]


def read_json(path, want, limit=1024 * 1024, *, private=False):
    return stable_json(read_bytes(path, want, limit, private=private))


def directory(path, roster):
    need(path.is_dir() and not path.is_symlink() and stat.S_IMODE(path.stat().st_mode) == 0o700
         and {p.name for p in path.iterdir()} == roster, "e431-private-directory-roster")


def verify_stage(want):
    sources = stage_lock(HERE, MANIFEST, want, FILES)
    need(sources["PROSPECTIVE_E431.md"] == PROTOCOL and all(sources[k] == v for k, v in KNOWN.items()),
         "e431-stage-protocol-or-ancestry")


def test_bundle(path, encoding, scope=SCOPE, token_pin=TOKEN):
    directory(path, BASE_FILES)
    token = read_json(path / "token-receipt.safe.json", token_pin, 65536)
    feature = read_json(path / "encoding.safe.json", encoding, 65536)
    need(token["study"] == TOK_STUDY and token["role"] == scope.role
         and token["source_safe_sha256"] == scope.source and token["blind_input_sha256"] == scope.wire
         and token["questions"] == scope.questions and token["encoder_revision"] == E419_REVISION
         and token["tokenizer_sha256"] == E419_TOKENIZER and token["long_input_policy_sha256"] == E419_LONG_POLICY
         and token["no_truncation"] is True and token["gold_or_model_scores_opened"] is False,
         "e431-token-test-scope")
    need(feature["study"] == E419_ENCODE_STUDY and feature["role"] == scope.role
         and feature["source_receipt_sha256"] == token_pin and feature["encoder_revision"] == E419_REVISION
         and feature["input_token_sha256"] == token["tokens_sha256"] and feature["dtype"] == "FP32"
         and feature["dimension"] == scope.dimension and feature["native_ranked_or_any_labels_opened"] is False,
         "e431-encoding-test-scope")
    canary = feature["canary"]
    need(canary["same_shape_repeat_exact"] is True and canary["duplicate_exact"] is True
         and 0 <= canary["padding_max_abs"] <= 3e-5 and canary["different_input_delta"] > 1e-5,
         "e431-generated-encoder-qualification")
    qref, kref, kinds, offsets, qn, kn = lexical_arrays(
        read_bytes(path / "tokens.private.npz", token["tokens_sha256"], CAP_BYTES), token, scope)
    need(feature["query"]["logical_sequences"] == qn and feature["passage"]["logical_sequences"] == kn,
         "e431-test-feature-geometry")
    q, k = feature_arrays(read_bytes(path / "features.private.npz", feature["features_sha256"], CAP_BYTES),
                          scope.dimension, qn, kn)
    bindings = {"token_receipt_sha256": token_pin, "encoding_receipt_sha256": encoding,
                "tokens_sha256": token["tokens_sha256"], "features_sha256": feature["features_sha256"],
                "blind_input_sha256": scope.wire, "source_safe_sha256": scope.source}
    return Corpus(scope, q, k, qref, kref, kinds, offsets, None, None, bindings)


def score_arrays(data, rows, candidates, methods, dtype):
    with np.load(BytesIO(data), allow_pickle=False) as a:
        need(set(a.files) == ARR_KEYS and len(a.files) == len(ARR_KEYS), "e431-rank-array-fields")
        scores, ranks, offsets = (a[k] for k in ("scores", "ranked_ordinals", "candidate_indptr"))
    need(scores.dtype == dtype and ranks.dtype == np.int32 and offsets.dtype == np.int64
         and scores.shape == ranks.shape == (methods, candidates) and offsets.shape == (rows + 1,)
         and offsets[0] == 0 and offsets[-1] == candidates and (np.diff(offsets) > 0).all()
         and np.isfinite(scores).all() and np.array_equal(stable_ranking(scores, offsets), ranks),
         "e431-rank-array-geometry-order")
    return scores, ranks, offsets


def test_lexical(path, panel, receipt_pin=LEXICAL):
    directory(path, {"lexical.safe.json", "lexical-rank.private.npz"})
    receipt = read_json(path / "lexical.safe.json", receipt_pin, 65536)
    fields = {"study", "role", "source_safe_sha256", "blind_wire_sha256", "rank_sha256",
              "candidate_instances", "questions", "gold_opened", "implementation_sha256"}
    scope = panel.scope
    need(set(receipt) - {"ranking_wall_s"} == fields and receipt["study"] == LEX_STUDY
         and receipt["role"] == scope.role and receipt["source_safe_sha256"] == scope.source
         and receipt["blind_wire_sha256"] == scope.wire and receipt["gold_opened"] is False
         and pin(receipt["implementation_sha256"]) and receipt["questions"] == scope.questions
         and receipt["candidate_instances"] == scope.candidates, "e431-lexical-test-scope")
    raw = read_bytes(path / "lexical-rank.private.npz", receipt["rank_sha256"], 24 * 1024**2)
    scores, _, offsets = score_arrays(raw, scope.questions, scope.candidates, 1, np.float64)
    need(np.array_equal(offsets, panel.offsets) and (scores >= 0.).all(), "e431-lexical-exact-occurrences")
    return scores[0], {"lexical_receipt_sha256": receipt_pin, "lexical_rank_sha256": receipt["rank_sha256"],
                       "lexical_implementation_sha256": receipt["implementation_sha256"]}
