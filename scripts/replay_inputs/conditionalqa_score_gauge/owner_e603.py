"""Owner-local E603 adapter. Only authorized blind numeric files enter the gauge diagnostic."""

from argparse import ArgumentParser
from collections import Counter
import importlib
import json
import os
import stat
from io import BytesIO
from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter
from zipfile import BadZipFile, ZipFile

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

from gauge_e603 import ARMS, GaugeStop, check, run_all_arms


STUDY = "kam-e603-conditionalqa-score-gauge-v1"
E580 = "e9705d9ff444a83ec85cad1c187d897993b8a12ca719d07920d46764da770be9"
E580_RANK = "39e92c77bb12bf59cb176fc31b6d24dcc3973b54d5c3066db1474984b4081e53"
E572_HANDOFF = "5b34e3a733268c9bab25b3b105031fbae40f22abb68cf8c7bf8a27a7c80004dd"
LOCK = "ebec53e81654cea19a303146f240b4b4a162f9b98e90db64d5d9041911c93161"
ROOT = Path(__file__).resolve().parent
MANIFEST = "E603_STAGE.sha256"
CONFIG = {"e580_stage", "e495_stage", "fit", "handoff", "blind", "encoding", "rank"}
MEMBERS = {"PROSPECTIVE_E603.md", "README.md", "gauge_e603.py", "owner_e603.py",
           "fixture_e603.py", "GENERATED.safe.json"}


def config_paths(doc):
    check(type(doc) is dict and set(doc) == CONFIG
          and all(type(s) is str and Path(s).is_absolute() and Path(s).resolve(strict=True) == Path(s)
                  for s in doc.values()), "exact-label-free-input-paths")
    return {name: Path(s) for name, s in doc.items()}


def source_folder(path, expected, members, pinned_file_mib=1):
    manifest = path/expected
    check(manifest.resolve(strict=True) == manifest and manifest.is_file(), "exact-source-manifest-path")
    with manifest.open("rb") as stream:
        data = stream.read(16385)
    records = [entry.split("  ", 1) for entry in data.decode("ascii").splitlines()]
    check(len(data) <= 16384 and len(records) == len(members)
          and {p for _, p in records} == members, "exact-source-file-roster")
    for pin, name in records:
        file = path/name
        check(file.resolve(strict=True) == file and file.is_file()
              and 0 < file.stat().st_size <= pinned_file_mib*1024*1024
              and sha256(file.read_bytes()).hexdigest() == pin, "exact-source-file-bytes")
    return sha256(data).hexdigest()


def import_e580(path):
    names = {"PROSPECTIVE_E580_E581.md", "common_e580.py", "score_e580.py", "grade_e581.py",
             "fixture_e580_e581.py", "GENERATED.safe.json", "README.md"}
    check(source_folder(path, "E580_E581_STAGE.sha256", names) == E580, "exact-e580-source-manifest")
    sys.path.insert(0, str(path))
    try:
        common = importlib.import_module("common_e580")
        source = importlib.import_module("score_e580")
        check(all(Path(x.__file__).resolve() == path/(x.__name__+".py") for x in (common, source)),
              "exact-e580-loaded-scorer-origin")
    finally:
        sys.path.pop(0)
    return common, source


def read_refs(raw, expected_members, requests, occurrences, max_zip_size):
    """Verify archive membership and decode only three known structural arrays."""
    widths = {"query_reference": (np.int32, requests), "candidate_reference": (np.int32, occurrences),
              "candidate_indptr": (np.int64, requests+1)}
    with ZipFile(BytesIO(raw)) as packed:
        entries = packed.infolist()
        check(len(entries) == len(expected_members)
              and {x.filename for x in entries} == {n+".npy" for n in expected_members}
              and sum(x.file_size for x in entries) <= max_zip_size, "complete-token-archive-schema")
        out = {}
        for field, (dtype, size) in widths.items():
            name = field+".npy"
            check(packed.getinfo(name).file_size <= dtype().itemsize*size+4096,
                  "bounded-structural-reference-member")
            with packed.open(name) as stream:
                arr = np.load(stream, allow_pickle=False)
            check(arr.dtype == dtype and arr.shape == (size,), "exact-structural-reference-type-and-size")
            out[field] = arr
    return out


def materialize_refs(refs, rank, features, requests, occurrences, max_width, counts):
    ptr, qref, kref = (refs[key] for key in ("candidate_indptr", "query_reference", "candidate_reference"))
    query, passage = (features[key] for key in ("query", "passage"))
    check(ptr.dtype == np.int64 and ptr.shape == (requests+1,) and ptr[0] == 0 and ptr[-1] == occurrences
          and (np.diff(ptr) > 0).all() and (np.diff(ptr) <= max_width).all()
          and np.array_equal(ptr, rank["candidate_indptr"])
          and np.array_equal(kref, rank["candidate_reference"]), "complete-same-archive-bank-geometry")
    check(Counter(map(int, np.diff(ptr))) == counts, "same-source-width-census")
    for vec, ind in ((query, qref), (passage, kref)):
        check(ind.dtype == np.int32 and (ind >= 0).all() and (ind < len(vec)).all()
              and np.unique(ind).size == len(vec), "reference-array-covers-exact-carrier")
    return query[qref], passage[kref], ptr


def read_panel(config, c, source):
    source_doc, widths = source.source_header(config["handoff"], E572_HANDOFF, c.E572, c.HELD)
    requests, occurrences = 802, 81_558
    c.check(source_doc["census"], {"requests": requests, "candidate_occurrences": occurrences,
                                  "full_bank_width_below_five_endpoints": 0}, "exact-e603-original-held-counts")
    rank = c.record(config["rank"]/"rank.safe.json", E580_RANK, private=True)
    c.check(rank, {**c.stage(E580), "study": c.RANK, "role": c.HELD, "status": "complete",
                   "release_id": source_doc["release_id"], "rows": requests, "candidate_occurrences": occurrences,
                   "short_bank_endpoints": 0, "arms": list(c.ARMS[c.HELD]), "no_gold_or_pairs_opened": True,
                   "no_other_query_used_for_scoring": True, "repeat_and_compatible_bits_exact": True,
                   "fit_sha256": c.FIT, "matrix_sha256": c.MATRICES, "e495_stage_sha256": c.E495},
            "original-label-free-e580-complete-rank-receipt")
    pins = rank["source_pins"]
    parents = {key: source_doc[key] for key in ("source_safe_sha256", "blind_receipt_sha256", "tokens_sha256",
                                                "request_index_sha256", "lexical_terms_sha256")}
    parents.update({"handoff_sha256": E572_HANDOFF, "materializer_stage_sha256": c.E572})
    c.check(pins, parents, "exact-e580-source-commitments")
    c.require(set(pins) == set(parents)|{"features_sha256", "encoding_receipt_sha256"}
              and all(c.is_pin(value) for value in pins.values()) and c.is_pin(rank["ranking_sha256"]),
              "exact-original-feature-and-rank-pins")
    arrays = c.npz(c.read(config["rank"]/source.PRIVATE_RANK, rank["ranking_sha256"], c.CAP, private=True),
                   source.RANK_FIELDS)
    original_scores, original_ranks = arrays["scores"], arrays["ranked_ordinals"]
    c.require(original_scores.dtype == np.float64 and np.isfinite(original_scores).all()
              and original_scores.shape == original_ranks.shape == (len(c.ARMS[c.HELD]), occurrences)
              and original_ranks.dtype == np.int32 and arrays["candidate_indptr"].dtype == np.int64
              and arrays["candidate_reference"].dtype == np.int32, "exact-frozen-score-archive-schema")
    blind = config["blind"]
    receipt = c.record(blind/"token-receipt.safe.json", source_doc["blind_receipt_sha256"], private=True)
    c.check(receipt, {"study": c.SOURCE_STUDY, "role": c.HELD, "source_safe_sha256": c.E570,
                      "questions": requests, "candidate_instances": occurrences, "encoder_revision": c.E5,
                      "tokenizer_sha256": c.TOKENIZER, "long_input_policy_sha256": c.LONG, "table_rows": 0,
                      "no_truncation": True, "gold_or_model_scores_opened": False,
                      "native_raw_files_or_gold_key_opened_by_blind_process": False,
                      **{k: source_doc[k] for k in ("tokens_sha256", "request_index_sha256")}},
            "complete-frozen-original-numeric-reference-release")
    ids = c.npz(c.read(blind/"request-index.private.npz", receipt["request_index_sha256"], c.MIB, private=True),
                {"request_ids"})["request_ids"]
    source.check_ids(ids, requests)
    c.require(arrays["request_ids"].dtype == np.uint8 and np.array_equal(ids, arrays["request_ids"]),
              "exact-request-order-seal-match")
    counts = {name: receipt["unique_"+name+"_tokens"] for name in ("query", "passage")}
    c.require(0 < counts["query"] <= requests and 0 < counts["passage"] <= occurrences,
              "bounded-original-unique-feature-counts")
    encoding = source.encoding_header(config["encoding"], pins["encoding_receipt_sha256"], c.HELD, source_doc, counts)
    c.check(encoding, {"features_sha256": pins["features_sha256"]}, "exact-same-feature-matrix-byte-commitment")
    feats = c.npz(c.read(config["encoding"]/"features.private.npz", encoding["features_sha256"], c.CAP, private=True),
                  {"query", "passage"})
    for name, a in feats.items():
        c.require(a.dtype == np.float32 and a.shape == (counts[name], 384) and np.isfinite(a).all()
                  and np.max(np.abs(np.linalg.norm(a, axis=1)-1.)) < 2e-6, "exact-e419-normalized-carriers")
    refs = read_refs(c.read(blind/"tokens.private.npz", receipt["tokens_sha256"], c.CAP, private=True),
                     source.TOKEN_FIELDS, requests, occurrences, c.CAP)
    q, k, ptr = materialize_refs(refs, arrays, feats, requests, occurrences, c.MAX_WIDTH,
                                 {w: 2*n for w, n in widths.items()})
    indexes = {arm: rank["arms"].index(arm) for arm in ARMS}
    values = {arm: original_scores[i] for arm, i in indexes.items()}
    orders = {arm: original_ranks[i] for arm, i in indexes.items()}
    return q, k, ptr, values, orders, rank["ranking_sha256"], encoding["features_sha256"]


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("config", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--stage-sha256", required=True)
    args = parser.parse_args()
    try:
        start = perf_counter()
        check(source_folder(ROOT, MANIFEST, MEMBERS) == args.stage_sha256, "exact-e603-stage-seal")
        check(sha256((ROOT/"PROSPECTIVE_E603.md").read_bytes()).hexdigest() == LOCK, "exact-e603-locked-design")
        config = args.config
        check(config.is_absolute() and config.resolve(strict=True) == config, "absolute-owner-config")
        with os.fdopen(os.open(config, os.O_RDONLY|os.O_NOFOLLOW), "rb") as stream:
            st = os.fstat(stream.fileno())
            check(stat.S_ISREG(st.st_mode) and st.st_uid == os.getuid() and st.st_mode&0o077 == 0 and
                  0 < st.st_size <= 8192, "bounded-owner-config")
            config_bytes = stream.read(8193)
        check(len(config_bytes) == st.st_size, "exact-config-read-size")
        config = config_paths(json.loads(config_bytes))
        c, source = import_e580(config["e580_stage"])
        check(c.strict(config_bytes) == {k: str(v) for k, v in config.items()}, "strict-config-replay")
        with threadpool_limits(limits=2):
            check(all(0 < x["num_threads"] <= 2 for x in threadpool_info()), "bounded-blas-threads")
            core, owner = source.stock_source(config["e495_stage"])
            c.require(c.digest(Path(core[2].__file__).read_bytes()) == c.PIPE and core[0].SCALE == 20,
                      "exact-original-e492-score-call")
            fit, all_matrices, _ = owner.read_fit(c.E495, config["fit"], c.FIT, core, want_projectors=False)
            c.check(fit, {"matrix_sha256": c.MATRICES}, "historical-only-certified-residual")
            q, k, ptr, values, orders, ranking_sha, feature_sha = read_panel(config, c, source)
            results = run_all_arms(q, k, ptr, {arm: all_matrices[arm] for arm in ARMS}, values, orders)
        elapsed = perf_counter()-start
        check(elapsed < 180., "bounded-local-wall-time")
        info = {"study": STUDY, "protocol_sha256": LOCK, "stage_sha256": args.stage_sha256,
                "e580_stage_sha256": E580, "e580_rank_receipt_sha256": E580_RANK,
                "whole_rank_archive_sha256": ranking_sha, "whole_feature_file_sha256": feature_sha,
                "e495_fit_selection_sha256": c.FIT, "e495_matrix_sha256": c.MATRICES,
                "parent_handoff_sha256": E572_HANDOFF, "role": c.HELD, "application_seconds": elapsed,
                "numeric_token_payloads_decoded": False, "gold_or_pairs_opened": False,
                "predictive_metrics_calculated": False, "array_or_identifier_output": False,
                "numpy_version": np.__version__, **results}
        print(c.release(args.output, "geometry.safe.json", info))
    except GaugeStop as error:
        raise SystemExit("e603-stop-"+str(error)) from None
    except (ValueError, KeyError, OSError, TypeError, ImportError, BadZipFile, OverflowError, RuntimeError):
        raise SystemExit("e603-stop-exact-owner-admission") from None


if __name__ == "__main__":
    main()
