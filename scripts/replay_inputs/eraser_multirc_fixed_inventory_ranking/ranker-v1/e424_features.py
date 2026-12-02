"""Validate frozen E419 arrays without loading an encoder or opening dev gold."""

from dataclasses import dataclass
from io import BytesIO
import stat

import numpy as np

from e424_io import lines, need, pin, read_bytes, stable_json
from export_finqa_role_labels import LABEL_STUDY, OWNER_PIN


E419_REVISION = "ffb93f3bd4047442299a41ebb6fa998a38507c52"
E419_TOKENIZER = "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66"
E419_LONG_POLICY = "38a2b7cca1ca32fe3c9dbdf99386205ad00480fec3c4d590667f8412c7ca05c4"
E419_ENCODE_STUDY = "kam-finqa-frozen-e5-encoded-e419-v2"
E419_TRAIN_TOKEN_STUDY = "kam-finqa-frozen-e5-train-input-e419-v1"
E419_DEV_TOKEN_STUDY = "kam-finqa-frozen-e5-dev-input-e419-v2"
DEV_SOURCE = "b831f786c0a5be0c17d6e93a60bc0a9481c101beef96151e502130129702e873"
BASE_FILES = {"token-receipt.safe.json", "tokens.private.npz", "encoding.safe.json", "features.private.npz"}
LABEL_FILES = {"owner-labels.safe.json", "role-labels.private.jsonl"}
TOKEN_ARRAY_NAMES = {"query_sequence_indptr", "query_tokens", "query_reference",
                     "candidate_sequence_indptr", "candidate_tokens", "candidate_reference",
                     "candidate_kind", "candidate_indptr"}
LABEL_FIELDS = {"study", "role", "source_safe_sha256", "blind_input_sha256", "upstream_support_sha256",
                "labels_sha256", "questions", "components", "safe_support_ordinals_only",
                "author_id_or_execution_answer_exported"}
CAP_BYTES = 128 * 1024**2


@dataclass(frozen=True)
class Scope:
    role: str
    source: str
    wire: str
    questions: int
    components: int | None
    support: str | None = None
    dimension: int = 384
    candidates: int | None = None


NATIVE = {
    "fit": Scope("fit", OWNER_PIN, "529225b9345a4620313f575c296c8957acfecfb0db114cd561c79e444e616191",
                 3021, 433, "f3f743305a1aea1a2256e7d2dab09b0e8b42d65b2c5394a4d1ebe7d873f9d306",
                 candidates=93454),
    "tuning": Scope("tuning", OWNER_PIN, "013e078600a781e1c52e9b099707c763abcce6349444fc3a74c86cb6a91a5111",
                    449, 78, "55f8c2d18f6b65e561e8e48e47c542f284fdf9a7311742d393fa0c08fc1dc6d7",
                    candidates=13197),
    "official-development": Scope("official-development", DEV_SOURCE,
                                  "5ddf9db8db8771430e999140a47faab339bf692b2b2a7922881075601c87759b",
                                  883, None, candidates=26834),
}


@dataclass(frozen=True)
class Corpus:
    scope: Scope
    query_vectors: np.ndarray
    key_vectors: np.ndarray
    qref: np.ndarray
    kref: np.ndarray
    kinds: np.ndarray
    offsets: np.ndarray
    groups: tuple | None
    supports: tuple | None
    pins: dict

    @property
    def sizes(self):
        return np.diff(self.offsets)


def safe_document(root, filename, wanted):
    return stable_json(read_bytes(root / filename, wanted, 65536, private=False))


def lexical_arrays(data, receipt, scope):
    with np.load(BytesIO(data), allow_pickle=False) as bundle:
        need(len(bundle.files) == len(TOKEN_ARRAY_NAMES) and set(bundle.files) == TOKEN_ARRAY_NAMES,
             "e419-token-array-roster")
        n = scope.questions
        candidate_count = receipt["candidate_instances"]
        need(type(candidate_count) is int and n <= candidate_count <= n * 8192
             and (scope.candidates is None or candidate_count == scope.candidates), "e419-candidate-census")
        qref, kref, kinds, offsets = (bundle[k] for k in
                                     ("query_reference", "candidate_reference", "candidate_kind", "candidate_indptr"))
        need(qref.dtype == kref.dtype == np.dtype(np.int32) and kinds.dtype == np.dtype(np.uint8)
             and offsets.dtype == np.dtype(np.int64) and qref.shape == (n,) and kref.shape == kinds.shape ==
             (candidate_count,) and offsets.shape == (n + 1,) and offsets[0] == 0
             and offsets[-1] == candidate_count and (np.diff(offsets)>0).all()
             and (kinds <= 1).all() and int(kinds.sum()) == receipt["table_rows"], "e419-candidate-coordinate-schema")
        unique_q = receipt["unique_query_tokens"]
        unique_k = receipt["unique_passage_tokens"]
        for role, reference, count, total in (
                ("query", qref, unique_q, receipt["query_unique_token_total"]),
                ("candidate", kref, unique_k, receipt["passage_unique_token_total"])):
            need(type(count) is int and 0 < count <= len(reference)
                 and len(np.unique(reference)) == count and reference.min() == 0
                 and reference.max() == count - 1, "e419-deduplicated-reference-coverage")
            seq, tokens = bundle[role + "_sequence_indptr"], bundle[role + "_tokens"]
            need(seq.dtype == np.dtype(np.int64) and tokens.dtype == np.dtype(np.int32) and
                 seq.shape == (count + 1,) and tokens.shape == (total,) and seq[0] == 0
                 and seq[-1] == total and (np.diff(seq) >= 4).all() and (np.diff(seq) <= 8192).all()
                 and ((0 < tokens) & (tokens < 30522)).all()
                 and (tokens[seq[:-1]] == 101).all() and (tokens[seq[1:] - 1] == 102).all(),
                 "e419-token-envelope")
            key = "query" if role == "query" else "passage"
            need(int((np.diff(seq) > 512).sum()) == receipt[f"long_{key}_sequences"],
                 "e419-overlength-census")
    return qref, kref, kinds, offsets, unique_q, unique_k


def feature_arrays(data, dimension, q_count, k_count):
    with np.load(BytesIO(data), allow_pickle=False) as bundle:
        need(len(bundle.files) == 2 and set(bundle.files) == {"query", "passage"}, "e419-feature-array-roster")
        q, k = bundle["query"], bundle["passage"]
        for value, count in ((q, q_count), (k, k_count)):
            need(value.dtype == np.dtype(np.float32) and value.shape == (count, dimension)
                 and np.isfinite(value).all()
                 and (abs(np.linalg.norm(value.astype(np.float64), axis=1) - 1.0) < 2e-6).all(),
                 "e419-feature-normalization-or-shape")
    return q, k


def labelled(root, scope, expected, offsets):
    safe = safe_document(root, "owner-labels.safe.json", expected)
    need(type(safe) is dict and set(safe) == LABEL_FIELDS
         and safe["study"] == LABEL_STUDY and safe["role"] == scope.role
         and safe["source_safe_sha256"] == scope.source and safe["blind_input_sha256"] == scope.wire
         and safe["upstream_support_sha256"] == scope.support
         and safe["safe_support_ordinals_only"] is True
         and safe["author_id_or_execution_answer_exported"] is False
         and type(safe["questions"]) is int and safe["questions"] == scope.questions
         and type(safe["components"]) is int and safe["components"] == scope.components,
         "e424-owner-label-receipt")
    raw = read_bytes(root / "role-labels.private.jsonl", safe["labels_sha256"], 8 * 1024**2)
    groups, labels = [], []
    for ordinal, row in enumerate(lines(raw, scope.questions)):
        width = int(offsets[ordinal + 1] - offsets[ordinal])
        need(type(row) is dict and set(row) == {"ordinal", "component", "support_ordinals"}
             and type(row["ordinal"]) is int and row["ordinal"] == ordinal and pin(row["component"]),
             "e424-opaque-support-coordinate")
        ids = row["support_ordinals"]
        need(type(ids) is list and ids and all(type(i) is int and 0 <= i < width for i in ids)
             and ids == sorted(set(ids)), "e424-support-ordinal-set")
        groups.append(row["component"])
        labels.append(tuple(ids))
    need(len(set(groups)) == scope.components, "e424-opaque-component-census")
    return tuple(groups), tuple(labels)


def bundle(root, scope, token_pin, encoding_pin, label_pin=None):
    protected = scope.components is not None
    need(protected == (label_pin is not None) and root.is_dir() and not root.is_symlink()
         and stat.S_IMODE(root.stat().st_mode) == 0o700
         and {p.name for p in root.iterdir()} == BASE_FILES | (LABEL_FILES if protected else set()),
         "e424-physical-role-bundle")
    receipt = safe_document(root, "token-receipt.safe.json", token_pin)
    token_study = E419_TRAIN_TOKEN_STUDY if protected else E419_DEV_TOKEN_STUDY
    need(receipt["study"] == token_study and receipt["role"] == scope.role
         and receipt["source_safe_sha256"] == scope.source
         and receipt["blind_input_sha256"] == scope.wire and receipt["questions"] == scope.questions
         and receipt["encoder_revision"] == E419_REVISION and receipt["tokenizer_sha256"] == E419_TOKENIZER
         and receipt["long_input_policy_sha256"] == E419_LONG_POLICY and receipt["no_truncation"] is True
         and receipt["gold_or_model_scores_opened"] is False, "e419-token-receipt-scope")
    encoded = safe_document(root, "encoding.safe.json", encoding_pin)
    need(encoded["study"] == E419_ENCODE_STUDY and encoded["role"] == scope.role
         and encoded["source_receipt_sha256"] == token_pin and encoded["encoder_revision"] == E419_REVISION
         and encoded["input_token_sha256"] == receipt["tokens_sha256"] and encoded["dtype"] == "FP32"
         and encoded["dimension"] == scope.dimension and encoded["native_ranked_or_any_labels_opened"] is False,
         "e419-feature-receipt-scope")
    canary = encoded["canary"]
    need(canary["same_shape_repeat_exact"] is True and canary["duplicate_exact"] is True
         and 0 <= canary["padding_max_abs"] <= 3e-5 and canary["different_input_delta"] > 1e-5,
         "e419-generated-encoder-qualification")
    qref, kref, kinds, offsets, qn, kn = lexical_arrays(
        read_bytes(root / "tokens.private.npz", receipt["tokens_sha256"], CAP_BYTES), receipt, scope)
    need(encoded["query"]["logical_sequences"] == qn and encoded["passage"]["logical_sequences"] == kn,
         "e419-feature-receipt-logical-counts")
    q, k = feature_arrays(read_bytes(root / "features.private.npz", encoded["features_sha256"], CAP_BYTES),
                          scope.dimension, qn, kn)
    groups, positives = labelled(root, scope, label_pin, offsets) if protected else (None, None)
    return Corpus(scope, q, k, qref, kref, kinds, offsets, groups, positives,
                  {"token_receipt_sha256": token_pin, "encoding_receipt_sha256": encoding_pin,
                   "tokens_sha256": receipt["tokens_sha256"], "features_sha256": encoded["features_sha256"],
                   "blind_input_sha256": scope.wire, "source_safe_sha256": scope.source,
                   "owner_label_receipt_sha256": label_pin})
