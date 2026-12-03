"""E525 owner-only exact E509 replay and original fit-feature selection."""

from argparse import ArgumentParser
from hashlib import sha256
from importlib import import_module
from pathlib import Path
import os
import re
import sys
from types import SimpleNamespace


STUDY = "kam-mashqa-e525-fit-history-geometry-manipulation-v1"
HERE = Path(__file__).resolve().parent
E509_STAGE = "4c5a9ca69181692147ae09b138fd1f2408ac5fce7be5d262fbe9f7131d9d461c"
E509_ARCHIVE = "c410dcb5b967c59904ab243c873519ced6421275c50cbb28cacb11112905796c"
E509_AGGREGATE = "cba01ae0480d3b44cb90fd48893772694c272280b2b9e086906899c0305aa291"
ROSTER = {"README.md", "PROSPECTIVE_E525.md", "owner_e525.py", "geometry_e525.py",
          "fixture_e525.py", "GENERATED_E525.safe.json"}
MAX_THREADS = 2


def need(ok, reason):
    if not ok:
        raise ValueError("e525-" + reason)


def manifest(root, file, pin, required=None):
    need(root.is_absolute() and root.resolve(strict=True) == root and root.is_dir(), "canonical-source")
    path = root / file
    need(path.resolve(strict=True) == path and path.is_file() and path.stat().st_size <= 16000,
         "exact-source-ledger-path")
    content = path.read_bytes()
    need(re.fullmatch(r"[0-9a-f]{64}", pin) and sha256(content).hexdigest() == pin, "exact-source-ledger-sha256")
    items = {}
    for row in content.decode("ascii").splitlines():
        digest, item = row.split("  ", 1)
        member = root / item
        need(re.fullmatch(r"[A-Za-z0-9_.-]+", item) and item not in items and member.is_file()
             and member.resolve(strict=True) == member and sha256(member.read_bytes()).hexdigest() == digest,
             "exact-source-member-sha256")
        items[item] = digest
    if required is not None:
        need(items.keys() == required, "frozen-source-roster")
    return items


def module(path, name):
    obj = import_module(name)
    need(Path(obj.__file__).resolve() == path / (name + ".py"), "exact-source-import-origin")
    return obj


def bind_parent(path):
    pins = manifest(path, "E509_STAGE.sha256", E509_STAGE)
    sys.path.insert(0, str(path))
    e509 = module(path, "owner_e509")
    need(pins.keys() == e509.FILES and pins["PROSPECTIVE_E509.md"] == e509.PROTOCOL
         and Path(e509.broader.__file__).resolve() == path / "broader_e509.py", "pinned-parent-census-source")
    return e509


def verify_historical_shape(e509, historical, config_digest):
    e509.fits_fixed(historical, {
        "study": e509.STUDY, "role": "fit", "stage_sha256": E509_STAGE, "protocol_sha256": e509.PROTOCOL,
        "config_sha256": config_digest, "e476_stage_sha256": e509.E476_STAGE, "e476_stop_sha256": e509.E476_STOP,
        "e472_provision_sha256": e509.E472_PROVISION, "e450_handoff_sha256": e509.E450_HANDOFF,
        "e451_selection_sha256": e509.E451_SELECTION, "exact_previous_choice_replayed": True,
        "held_or_tuning_role_payloads_opened": False, "features_weights_or_scores_opened": False,
        "row_specific_artifacts_emitted": False, "numeric_rank_or_training_effect_admitted": False,
    }, "e509-stamped-fit-scope-for-e525")
    e509.fits_fixed(historical["census"], {
        "role": "fit", "ordinary_endpoints": 5600, "original_components": 2533, "chosen_components": 1340,
        "historical_original_components": 235, "historical_exact_pairs_selected_again": 235,
        "newly_covered_components": 1105, "fit_source_capacity_pass": True,
    }, "e509-stamped-1340-component-census-for-e525")


def extract_exact_replay(e509, p, m, cfg, historical):
    """Expose the unchanged E509 fitting-side census output, inside one owner process."""
    original_module = e509.broader
    captured = []

    def receiver(corpus, docs, values, queries, handles, key, prior):
        need(not captured, "single-parent-census-observation")
        chosen, counts = original_module.census(corpus, docs, values, queries, handles, key, prior)
        captured.append((corpus, tuple(chosen), tuple(prior)))
        return chosen, counts

    e509.broader = SimpleNamespace(ROWS=original_module.ROWS, COMPONENTS=original_module.COMPONENTS, census=receiver)
    try:
        counts, digest, artifacts = e509.replay_fit(p, m, cfg)
    finally:
        e509.broader = original_module
    need(len(captured) == 1 and counts == historical["census"]
         and digest == historical["new_private_fit_pair_coordinate_commitment_sha256"]
         and artifacts == historical["fit_only_bindings"], "bitwise-e509-complete-census-and-commitments")
    return captured[0], artifacts


def fixed_numeric(m, corpus, folder, expected_encoding, expected_features):
    import numpy as np

    need(folder.is_absolute() and folder.resolve(strict=True) == folder and folder.is_dir(),
         "canonical-fit-encoding-folder")
    need({p.name for p in folder.iterdir()} == {"encoding.safe.json", "features.private.npz"},
         "fit-feature-folder-no-other-roles")
    need(corpus.scope.role == "fit" and corpus.pins["encoding_receipt_sha256"] == expected_encoding
         and corpus.pins["features_sha256"] == expected_features, "same-e451-original-role-numeric-pins")
    meta = m.c.safe(folder / "encoding.safe.json", expected_encoding)
    qn = int(corpus.qref.max()) + 1
    kn = int(corpus.kref.max()) + 1
    need(np.array_equal(np.unique(corpus.qref), np.arange(qn)) and
         np.array_equal(np.unique(corpus.kref), np.arange(kn)), "complete-bounded-original-token-reference-sets")
    need(meta["study"] == "kam-finqa-frozen-e5-encoded-e419-v2" and meta["role"] == "fit"
         and meta["source_receipt_sha256"] == corpus.pins["token_receipt_sha256"]
         and meta["input_token_sha256"] == corpus.pins["tokens_sha256"]
         and meta["encoder_revision"] == m.c.custody0.E5_REVISION and meta["dtype"] == "FP32" and meta["dimension"] == 384
         and meta["canary"]["same_shape_repeat_exact"] is True and meta["canary"]["duplicate_exact"] is True
         and meta["native_ranked_or_any_labels_opened"] is False and meta["query"]["logical_sequences"] == qn
         and meta["passage"]["logical_sequences"] == kn and meta["features_sha256"] == expected_features,
         "exact-protected-original-e419-feature-role-and-schema")
    vectors = m.c.features0.feature_arrays(
        m.io.read_bytes(folder / "features.private.npz", expected_features, m.c.CAP), 384, qn, kn)
    return vectors


def coordinates(pair):
    return pair.document, pair.first, pair.second


def cases_from(corpus, selected, history, query, bank, module):
    import numpy as np

    anchors = {p.component: coordinates(p) for p in history}
    need(len(anchors) == 235 and len(selected) == 1340, "exact-native-structural-census")
    result = []
    for p in selected:
        i, j = p.first, p.second
        need(i < j and corpus.groups[i] == corpus.groups[j] == p.component, "exact-fit-component-native-order")
        first = corpus.kref[corpus.offsets[i]:corpus.offsets[i + 1]]
        second = corpus.kref[corpus.offsets[j]:corpus.offsets[j + 1]]
        need(np.array_equal(first, second), "both-endpoints-complete-original-bank-reference-order")
        gold_a, gold_b = set(corpus.supports[i]), set(corpus.supports[j])
        exclusive_a, exclusive_b = sorted(gold_a - gold_b), sorted(gold_b - gold_a)
        common = len(gold_a & gold_b)
        need(len(exclusive_a) == p.a_only and len(exclusive_b) == p.b_only and p.common == common and
             p.union == len(gold_a | gold_b) and len(first) - p.union == p.background,
             "exact-original-opposing-exclusive-ordinals")
        historical = p.component in anchors
        if historical:
            need(coordinates(p) == anchors[p.component], "historical-anchor-coordinate-unchanged")
        direction_x = query[corpus.qref[i]].astype(np.float64) - query[corpus.qref[j]].astype(np.float64)
        direction_y = bank[first[exclusive_a]].astype(np.float64).mean(axis=0) - bank[first[exclusive_b]].astype(np.float64).mean(axis=0)
        # Independent scalar accumulation checks retain ordinal mapping, not machine-sign information.
        test_coords = (0, 64, 191, 383)
        for k in test_coords:
            direct = (sum(float(bank[first[a], k]) for a in exclusive_a) / len(exclusive_a) -
                      sum(float(bank[first[b], k]) for b in exclusive_b) / len(exclusive_b))
            need(abs(direct - direction_y[k]) < 1e-12, "independent-exclusive-key-centroid-alignment")
        result.append(module.Case(p.component, historical, (len(gold_a), len(gold_b)), common,
                                  len(first), direction_x, direction_y))
    need(sum(x.historical for x in result) == 235, "every-exact-existing-history-anchor-kept")
    return result


def execute(a):
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                 "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = str(MAX_THREADS)
    own = manifest(HERE, "E525_STAGE.sha256", a.stage_sha256, ROSTER)
    e509 = bind_parent(a.e509_source)
    core = module(HERE, "geometry_e525")
    from threadpoolctl import threadpool_info, threadpool_limits

    with threadpool_limits(limits=MAX_THREADS):
        p, m = e509.modules(a.e476_source)
        historical = m.io.stable_json(m.io.read_bytes(a.e509_aggregate, E509_AGGREGATE, 128 * 1024, private=False))
        verify_historical_shape(e509, historical, a.config_sha256)
        cfg = e509.read_config(a.config, a.config_sha256)
        selection, artifacts = extract_exact_replay(e509, p, m, cfg, historical)
        fit_corpus, selected, prior = selection
        query, bank = fixed_numeric(m, fit_corpus, a.fit_features, a.encoding_sha256, a.features_sha256)
        inspected = cases_from(fit_corpus, selected, prior, query, bank, core)
        pools = threadpool_info()
        need(pools and all(type(x["num_threads"]) is int and 0 < x["num_threads"] <= MAX_THREADS for x in pools),
             "verified-two-thread-geometry-budget")
        result = core.run(inspected)

    report = {
        "study": STUDY, "role": "fit", "stage_sha256": a.stage_sha256,
        "protocol_sha256": own["PROSPECTIVE_E525.md"], "e509_stage_sha256": E509_STAGE,
        "registered_e509_source_archive_sha256": E509_ARCHIVE, "e509_owner_aggregate_sha256": E509_AGGREGATE,
        "exact_e509_coordinate_commitment_sha256": historical["new_private_fit_pair_coordinate_commitment_sha256"],
        "e509_fit_only_bindings": artifacts, "original_e451_fit_encoding_receipt_sha256": a.encoding_sha256,
        "original_e451_fit_feature_data_sha256": a.features_sha256,
        "fit_only_geometry_no_weights_or_ranking_opened": True, "held_or_tuning_payload_opened": False,
        "learner_fitted_or_any_held_assessment_scored": False, "private_member_selection_exported": False,
        "known_math_thread_pool_sizes": [x["num_threads"] for x in pools], "result": result,
    }
    output = e509.canonical(a.output)
    need(output.parent.is_dir() and not output.exists() and not output.is_symlink(), "fresh-output-owner-census-path")
    m.io.fresh_owner(output)
    return m.io.write_new(output / "aggregate.safe.json", m.io.encode(report))


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("e509-source", "e509-aggregate", "e476-source", "config", "fit-features", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    for name in ("stage-sha256", "config-sha256", "encoding-sha256", "features-sha256"):
        parser.add_argument("--" + name, required=True)
    try:
        print(execute(parser.parse_args()))
    except (OSError, ValueError, KeyError, TypeError, IndexError, RuntimeError, ImportError) as exc:
        safe = str(exc)
        raise SystemExit(safe if re.fullmatch(r"e(?:509|525)-[0-9A-Za-z_-]+", safe) else
                         "e525-authenticated-fit-geometry-stopped") from None


if __name__ == "__main__":
    main()
