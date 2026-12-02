"""Authenticate both blinded ranking releases, then join the local E466 key."""

from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import stat

import numpy as np

from metrics_e471 import SEEDS, full_report, paired_scope, require, stable_full_order

STUDY = "kam-mashqa-e471-stock-and-center-owner-grade-v1"
PROTOCOL = "200fccc46601b9f1ff45950a85d73d477a46f448a2895a85754cb665ac5592ce"
HERE = Path(__file__).resolve().parent
E450 = "667b8f230e404156c07ab741b2664c3709737e951c5025dc2d2585418169c0e8"
E451_STAGE = "25e9f262f45721fd2a7e6180bdd3eddcec686e407645723ef0268fca285eb2b8"
E451 = "23bb72323f23dd84bd5e3e30db035e5e709502185be71c58a2e98393a0dd81a6"
E461 = "58b9e0844b53e1e7bcac567b1d6651fe1a0248b9e3711af43aec57e7c8ae9299"
E466_SOURCE = "98784d2345cad49cecd415d3362360f305c3dff3de297088f85fa8745fbfefa5"
E466_STAGE = "8bb7a5b60a2e0c9046b9441da5afd3257913de719ef300e5c8f0261b394515e2"
E466_TOKEN = "f058ab15912d5ba448e9dfeea9a056a514a5c5728a746e4d96d1f44e8d439779"
E466_ENCODING = "555c9d16a0516501346117c79f00139bd1039d24f7e60e1074c59380360f72f0"
E467_STAGE = "3b57f5e5af82850380b03ec987d8b53410a2b7fe9877ef69af7ca062300963aa"
ROLE = "unused-train-assessment"
LABEL_STUDY = "kam-mashqa-unused-train-assessment-owner-key-e466-v1"
SCORE_SHAPE = (1544, 58904)
STOCK_FIXED = ("frozen_cosine", "bm25", "hybrid")
STOCK_FITTED = ("true", "permuted", "query_blind")
CORRECTED = ("stock", "global", "conditional", "donor")
STAGE_FILES = {"PROSPECTIVE_E471.md", "metrics_e471.py", "owner_e471.py", "fixture_e471.py", "GENERATED_E471.safe.json", "README.md"}
BOUND = 128 * 1024**2


def digest(raw):
    return sha256(raw).hexdigest()


def wire(obj):
    return (json.dumps(obj, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False) + "\n").encode("ascii")


def pin(p):
    return type(p) is str and re.fullmatch(r"[0-9a-f]{64}", p) is not None


def read(path, seal, *, limit=BOUND, private=False):
    require(pin(seal) and path.is_absolute() and path == path.resolve(strict=True) and path.is_file(),
            "e471-authenticated-canonical-file")
    st = path.stat()
    require(0 < st.st_size <= limit and (not private or stat.S_IMODE(st.st_mode) == 0o600), "e471-bounded-private-shape")
    raw = path.read_bytes()
    require(digest(raw) == seal and len(raw) == st.st_size, "e471-original-content-pin")
    return raw


def strict_json(raw):
    def unique(fields):
        out = {}
        for key, value in fields:
            require(key not in out, "e471-duplicate-json-key")
            out[key] = value
        return out
    return json.loads(raw, object_pairs_hook=unique,
                      parse_constant=lambda _: require(False, "e471-nonfinite-json"))


def document(path, seal, *, private=False):
    d = strict_json(read(path, seal, limit=2*1024**2, private=private))
    require(type(d) is dict, "e471-source-receipt-object")
    return d


def static_fields(receipt, values, why):
    require(all(type(receipt.get(k)) is type(v) and receipt[k] == v for k, v in values.items()), why)


def verify_stage(seal):
    raw = read(HERE / "E471_STAGE.sha256", seal, limit=8192)
    names = {}
    for line in raw.decode("ascii").splitlines():
        h, name = line.split("  ", maxsplit=1)
        require(name in STAGE_FILES and name not in names, "e471-exact-source-file-roster")
        names[name] = h
        read(HERE / name, h, limit=2*1024**2)
    require(set(names) == STAGE_FILES and names["PROSPECTIVE_E471.md"] == PROTOCOL, "e471-original-protocol-pin")


def stock_arms():
    return ([{"arm": m, "seed": 0} for m in STOCK_FIXED] +
            [{"arm": m, "seed": seed} for m in STOCK_FITTED for seed in SEEDS])


def adjusted_arms():
    return [{"arm": m, "seed": seed} for m in CORRECTED for seed in SEEDS]


def rank_documents(a):
    original = document(a.stock_selection, E451)
    static_fields(original, {"stage_sha256": E451_STAGE, "e450_handoff_sha256": E450,
                             "native_development_or_test_opened": False}, "e471-exact-old-selection")
    checkpoints = original["checkpoints"]
    require(type(checkpoints) is list and len(checkpoints) == 15, "e471-original-checkpoint-count")
    roster = digest(wire(checkpoints))
    s = document(a.stock / "rank.safe.json", a.stock_sha256)
    c = document(a.corrected / "rank.safe.json", a.corrected_sha256)
    common = {"role": ROLE, "rows": SCORE_SHAPE[0], "candidates": SCORE_SHAPE[1],
              "native_gold_opened": False, "pair_metadata_opened": False, "device_type": "cuda",
              "checkpoint_roster_sha256": roster, "e451_stage_sha256": E451_STAGE, "e450_handoff_sha256": E450}
    static_fields(s, {**common, "study": "kam-mashqa-e470-unused-train-stock-ranked-v1",
                      "stage_sha256": a.e470_stage_sha256, "protocol_sha256": a.e470_protocol_sha256,
                      "source_e466_stage_sha256": E466_STAGE, "selection_sha256": E451,
                      "arms": stock_arms()}, "e471-exact-frozen-stock-rank-release")
    static_fields(c, {**common, "study": "kam-mashqa-e472-frozen-inventory-center-v1", "phase": "rank",
                      "stage_sha256": a.e472_stage_sha256, "protocol_sha256": a.e472_protocol_sha256,
                      "e467_stage_sha256": E467_STAGE, "e451_selection_sha256": E451,
                      "arms": adjusted_arms(), "e470_rank_sha256": a.stock_sha256,
                      "e470_score_data_sha256": s["score_data_sha256"], "e470_stage_sha256": a.e470_stage_sha256,
                      "e470_protocol_sha256": a.e470_protocol_sha256, "fit_sha256": a.fit_sha256,
                      "calibration_sha256": a.calibration_sha256, "alpha_zero_score_and_rank_bitwise_verified": True,
                      "query_feature_array_opened_by_correction": False,
                      "stock_lexical_hybrid_or_other_frozen_baselines_changed": False},
                  "e471-exact-corrected-release-and-provenance")
    blind = s["blind_artifacts"]
    require(c["blind_artifacts"] == blind and set(blind) == {"source_safe_sha256", "blind_input_sha256",
            "token_receipt_sha256", "tokens_sha256", "encoding_receipt_sha256", "features_sha256",
            "lexical_receipt_sha256", "lexical_scores_sha256"} and all(pin(v) for v in blind.values()),
            "e471-unchanged-blind-geometry-and-baselines")
    static_fields(blind, {"source_safe_sha256": E466_SOURCE, "token_receipt_sha256": E466_TOKEN,
                          "encoding_receipt_sha256": E466_ENCODING}, "e471-source-and-encoder-bound")
    cal = document(a.calibration, a.calibration_sha256)
    fit = document(a.fit, a.fit_sha256)
    base = {"study": c["study"], "protocol_sha256": c["protocol_sha256"], "stage_sha256": c["stage_sha256"],
            "e467_stage_sha256": c["e467_stage_sha256"], "e450_handoff_sha256": E450,
            "e451_stage_sha256": E451_STAGE, "e451_selection_sha256": E451}
    static_fields(fit, {**base, "phase": "fit"}, "e471-frozen-feature-fit-receipt")
    static_fields(cal, {**base, "phase": "calibration", "fit_sha256": a.fit_sha256,
                        "assessment_opened": False, "fit_gold_opened": False, "tuning_gold_read_only_for_alpha": True,
                        "frozen_seeds": list(SEEDS)}, "e471-frozen-train-only-calibration-receipt")
    require(set(cal["alpha_by_arm"]) == set(CORRECTED[1:]) and
            all(alpha in (0., .125, .25, .5, .75, 1.) for alpha in cal["alpha_by_arm"].values()) and
            c["alpha_by_arm"] == {"stock": 0., **cal["alpha_by_arm"]}, "e471-calibration-alpha-identity")
    return s, c


def numerical_rank(path, rank, offsets, n):
    raw = read(path / "ranking.private.npz", rank["score_data_sha256"], private=True)
    with np.load(BytesIO(raw), allow_pickle=False) as bundle:
        require(len(bundle.files) == 3 and set(bundle.files) == {"scores", "ranked_ordinals", "candidate_indptr"}
                and bundle["candidate_indptr"].dtype == np.int64
                and np.array_equal(bundle["candidate_indptr"], offsets), "e471-original-score-array-order-seal")
        scores, ranks = bundle["scores"], bundle["ranked_ordinals"]
    require(scores.shape[0] == n, "e471-exact-rank-arm-count")
    stable_full_order(scores, ranks, offsets)
    return scores, ranks


def token_order(a, s):
    source = document(a.materialization, E466_SOURCE)
    token = document(a.tokens / "token-receipt.safe.json", E466_TOKEN)
    static_fields(source, {"study": "kam-mashqa-unused-train-assessment-e466-v1", "stage_sha256": E466_STAGE,
                           "role": ROLE, "literal_source_role": "_train", "e461_projection_sha256": E461,
                           "explicit_twin_group_in_blind_wire": False, "owner_keys_transfer_authorized": False},
                  "e471-exact-source-materialization")
    static_fields(token, {"study": source["study"], "stage_sha256": E466_STAGE, "role": ROLE,
                          "source_safe_sha256": E466_SOURCE, "e461_projection_sha256": E461,
                          "blind_input_sha256": source["shape"]["blind_sha256"], "owner_keys_opened_by_token_process": False,
                          "gold_or_model_scores_opened": False, "table_rows": 0}, "e471-exact-blind-owner-token-receipt")
    blind = s["blind_artifacts"]
    static_fields(blind, {"blind_input_sha256": token["blind_input_sha256"], "tokens_sha256": token["tokens_sha256"]},
                  "e471-bound-native-opaque-row-order")
    names = {"query_sequence_indptr", "query_tokens", "query_reference", "candidate_sequence_indptr",
             "candidate_tokens", "candidate_reference", "candidate_kind", "candidate_indptr"}
    with np.load(BytesIO(read(a.tokens / "tokens.private.npz", token["tokens_sha256"], private=True)), allow_pickle=False) as npz:
        require(len(npz.files) == len(names) and set(npz.files) == names, "e471-exact-inherited-token-array-roster")
        kref, kinds, offsets = (npz[z] for z in ("candidate_reference", "candidate_kind", "candidate_indptr"))
    require(kref.shape == kinds.shape == (SCORE_SHAPE[1],) and kref.dtype == np.int32 and kinds.dtype == np.uint8
            and not np.any(kinds) and offsets.shape == (SCORE_SHAPE[0] + 1,) and offsets.dtype == np.int64
            and offsets[0] == 0 and offsets[-1] == len(kref) and np.diff(offsets).min() == 6 and np.diff(offsets).max() == 207,
            "e471-original-complete-occurrence-width")
    return source, kref, offsets


def owner_keys(a, source, refs, offsets):
    hashes = source["owner_key_pins"]
    require(set(hashes) == {"support_receipt_sha256", "labels_sha256", "held_twin_key_sha256", "held_twin_strata_sha256"}
            and all(pin(v) for v in hashes.values()), "e471-exact-original-owner-key-roster")
    owner = document(a.owner / "owner-labels.safe.json", hashes["support_receipt_sha256"], private=True)
    blind_bind = source["shape"]["blind_sha256"]
    static_fields(owner, {"study": LABEL_STUDY, "role": ROLE, "blind_input_sha256": blind_bind,
                          "labels_sha256": hashes["labels_sha256"], "questions": SCORE_SHAPE[0], "components": 772},
                  "e471-original-native-held-support-receipt")
    twins = document(a.owner / "role-twins.private.json", hashes["held_twin_key_sha256"], private=True)
    strata = document(a.owner / "role-strata.private.json", hashes["held_twin_strata_sha256"], private=True)
    static_fields(twins, {"study": LABEL_STUDY, "role": ROLE, "blind_sha256": blind_bind,
                          "labels_sha256": hashes["labels_sha256"]}, "e471-exact-owner-twin-receipt")
    static_fields(strata, {"study": LABEL_STUDY, "role": ROLE,
                           "held_twin_key_sha256": hashes["held_twin_key_sha256"]}, "e471-exact-owner-stratum-receipt")
    body = read(a.owner / "role-labels.private.jsonl", hashes["labels_sha256"], limit=2*1024**2, private=True)
    rows = tuple(strict_json(line) for line in body.splitlines())
    pairs = paired_scope(twins["twins"], strata["strata"], rows, refs, offsets)
    geo = source["assessment_source_geometry"]
    require(len(pairs.pairs) == 772 and int((pairs.union <= 5).sum()) == geo["union_fits_at_5"] == 231
            and int(pairs.both_feasible.sum()) == geo["both_endpoint_supports_fit_at_5"] == 501,
            "e471-original-source-strata-recomputed")
    return pairs


def main():
    parser = ArgumentParser(description=__doc__)
    for f in ("stock", "corrected", "tokens", "materialization", "stock-selection", "fit", "calibration", "owner", "output"):
        parser.add_argument("--" + f, type=Path, required=True)
    for f in ("stage-sha256", "stock-sha256", "corrected-sha256", "e470-stage-sha256", "e470-protocol-sha256",
              "e472-stage-sha256", "e472-protocol-sha256", "fit-sha256", "calibration-sha256"):
        parser.add_argument("--" + f, required=True)
    a = parser.parse_args()
    try:
        verify_stage(a.stage_sha256)
        stock, corrected = rank_documents(a)
        source, refs, offsets = token_order(a, stock)
        s, sr = numerical_rank(a.stock, stock, offsets, 18)
        c, cr = numerical_rank(a.corrected, corrected, offsets, 20)
        require(np.array_equal(s[3:8].view(np.uint64), c[:5].view(np.uint64))
                and np.array_equal(sr[3:8], cr[:5]), "e471-stock_bitwise_overlap")
        # No held annotation file is opened before both gradeable releases pass full authentication.
        pairs = owner_keys(a, source, refs, offsets)
        scores = np.concatenate((s, c[5:]))
        ranks = np.concatenate((sr, cr[5:]))
        arms = stock_arms() + adjusted_arms()[5:]
        data = full_report(scores, ranks, arms, pairs)
        data.update({"study": STUDY, "protocol_sha256": PROTOCOL, "stage_sha256": a.stage_sha256,
                     "role": ROLE, "e466_materialization_sha256": E466_SOURCE, "e466_token_sha256": E466_TOKEN,
                     "stock_receipt_sha256": a.stock_sha256, "corrected_receipt_sha256": a.corrected_sha256,
                     "fit_receipt_sha256": a.fit_sha256, "calibration_receipt_sha256": a.calibration_sha256,
                     "alpha_by_arm": corrected["alpha_by_arm"], "stock_overlap_bitwise": True,
                     "all_rank_files_authenticated_before_owner_keys": True, "only_safe_aggregates_emitted": True})
        out = a.output
        require(out.is_absolute() and out.parent == out.parent.resolve(strict=True), "e471-fresh-owner-output")
        raw = wire(data)
        fd = os.open(out, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw)
        print(digest(raw))
    except (OSError, ValueError, KeyError, OverflowError, TypeError, RuntimeError) as error:
        reason = str(error)
        raise SystemExit(reason if re.fullmatch(r"e471-[a-zA-Z0-9_-]+", reason)
                         else "e471-owner-graded-provenance-or-runtime-stop") from None


if __name__ == "__main__":
    main()
