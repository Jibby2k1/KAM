"""Generated-only E419 numeric bundle, model selection, and blind rank fixture."""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from e424_features import (E419_DEV_TOKEN_STUDY, E419_ENCODE_STUDY, E419_LONG_POLICY, E419_REVISION,
                           E419_TOKENIZER, E419_TRAIN_TOKEN_STUDY,
                           Scope, bundle)
from e424_io import Stop, digest, encode, stable_json, write_new
from e424_model import (CONTROL, PRIOR, TRUE, Panel, Ranker, Schedule, metrics, permute_support,
                        score_panel, stable_ranks, torch_policy)
from e424_stage import cli_device, save_rank, save_selection, verify_selection, zip_arrays
from export_finqa_role_labels import LABEL_STUDY

CFG = Schedule(dimension=8, rank=4, seeds=(1703, 1721), rates=(.015, .035), ages=(16, 48), batch=8)
STAGE = digest(b"fixture-generated-only")
FEATURE = np.eye(CFG.dimension, dtype=np.float32)
PASSAGES = np.array([FEATURE[0], FEATURE[1], FEATURE[2], -FEATURE[0],
                     -FEATURE[1], -FEATURE[2], FEATURE[3], -FEATURE[3]], dtype=np.float32)
KINDS = np.array([0, 0, 0, 0, 0, 0, 1, 1], dtype=np.uint8)


def role(path, name, count):
    path.mkdir(mode=0o700)
    labelled = name != "official-development"
    scope = Scope(name, digest(f"generated-source:{name}".encode()), digest(name.encode()), count,
                  count // 2 if labelled else None, digest(b"generated-support"),
                  dimension=CFG.dimension)
    qrefs, krefs, kinds, offsets, gold = [], [], [], [0], []
    keys = np.arange(len(KINDS), dtype=np.int32)
    for row in range(count):
        query = row % 2
        local = np.roll(keys if row % 3 else np.delete(keys, 2), row)
        qrefs.append(query)
        krefs.extend(local)
        kinds.extend(KINDS[local])
        offsets.append(len(krefs))
        wanted = ([3 + query, 6 + query] if row % 5 == 0 else [3 + query])
        labels = sorted(list(local).index(i) for i in wanted)
        gold.append({"ordinal": row, "component": digest(f"{name}:{row // 2}".encode()),
                     "support_ordinals": labels})
    tokens = {}
    for prefix, token_count, refs in (("query", 2, qrefs), ("candidate", len(KINDS), krefs)):
        sequences = [[101, 119, 1024, 1100 + i, 102] for i in range(token_count)]
        tokens[f"{prefix}_tokens"] = np.array(sequences, np.int32).ravel()
        tokens[f"{prefix}_sequence_indptr"] = np.arange(0, 5 * (token_count + 1), 5, dtype=np.int64)
        tokens[f"{prefix}_reference"] = np.array(refs, np.int32)
    tokens["candidate_kind"] = np.asarray(kinds, np.uint8)
    tokens["candidate_indptr"] = np.asarray(offsets, np.int64)
    token_wire = write_new(path / "tokens.private.npz", zip_arrays(tokens))
    feature_wire = write_new(path / "features.private.npz",
                             zip_arrays({"query": FEATURE[:2], "passage": PASSAGES}))
    token_receipt = {
        "study": E419_TRAIN_TOKEN_STUDY if labelled else E419_DEV_TOKEN_STUDY,
        "role": name, "source_safe_sha256": scope.source, "blind_input_sha256": scope.wire,
        "questions": count, "candidate_instances": len(krefs), "unique_query_tokens": 2,
        "unique_passage_tokens": len(KINDS), "query_unique_token_total": 10,
        "passage_unique_token_total": 5 * len(KINDS), "long_query_sequences": 0,
        "long_passage_sequences": 0, "table_rows": int(sum(kinds)), "encoder_revision": E419_REVISION,
        "tokenizer_sha256": E419_TOKENIZER, "long_input_policy_sha256": E419_LONG_POLICY,
        "no_truncation": True, "gold_or_model_scores_opened": False, "tokens_sha256": token_wire,
    }
    token_pin = write_new(path / "token-receipt.safe.json", encode(token_receipt))
    enc_pin = write_new(path / "encoding.safe.json", encode({
        "study": E419_ENCODE_STUDY, "role": name, "source_receipt_sha256": token_pin,
        "encoder_revision": E419_REVISION, "input_token_sha256": token_wire,
        "features_sha256": feature_wire, "dtype": "FP32", "dimension": CFG.dimension,
        "native_ranked_or_any_labels_opened": False, "query": {"logical_sequences": 2},
        "passage": {"logical_sequences": len(KINDS)}, "canary": {
            "same_shape_repeat_exact": True, "duplicate_exact": True,
            "padding_max_abs": 0.0, "different_input_delta": .2},
    }))
    label_pin = None
    if labelled:
        support = write_new(path / "role-labels.private.jsonl", b"".join(map(encode, gold)))
        label_pin = write_new(path / "owner-labels.safe.json", encode({
            "study": LABEL_STUDY, "role": name, "source_safe_sha256": scope.source,
            "blind_input_sha256": scope.wire, "upstream_support_sha256": scope.support,
            "labels_sha256": support, "questions": count, "components": count // 2,
            "safe_support_ordinals_only": True, "author_id_or_execution_answer_exported": False,
        }))
    return (path, scope, token_pin, enc_pin, label_pin), tuple(tuple(row["support_ordinals"]) for row in gold)


def rejects(call, expected):
    try:
        call()
    except Stop as error:
        assert str(error) == expected, str(error)
    else:
        raise AssertionError(f"missing stop for {expected}")


def check(root, device):
    cli_device(device)
    torch_policy()
    fit_input, _ = role(root / "fit", "fit", 30)
    tune_input, _ = role(root / "tuning", "tuning", 12)
    blind_input, generated_gold = role(root / "blind", "official-development", 14)
    fit, tune, blind = map(lambda args: bundle(*args), (fit_input, tune_input, blind_input))
    assert fit.sizes.min() != fit.sizes.max()
    initial = Panel(tune, device)
    cosine = score_panel(Ranker("frozen_cosine", 0, CFG, device), initial, CFG.batch)
    starting_true = score_panel(Ranker(TRUE, CFG.seeds[0], CFG, device), initial, CFG.batch)
    starting_null = score_panel(Ranker(CONTROL, CFG.seeds[0], CFG, device), initial, CFG.batch)
    assert np.array_equal(cosine, starting_true) and np.array_equal(starting_true, starting_null)
    for seed in CFG.seeds:
        shuffled, audit = permute_support(fit, seed)
        assert audit["overlap"] > 0 and shuffled != fit.supports
        for row, (before, after) in enumerate(zip(fit.supports, shuffled)):
            kinds = fit.kinds[fit.offsets[row]:fit.offsets[row + 1]]
            assert sorted(kinds[list(before)]) == sorted(kinds[list(after)])

    selected = root / "selected"
    bad_tune = replace(tune, groups=(fit.groups[0], *tune.groups[1:]))
    rejects(lambda: save_selection(root / "mixed-groups", fit, bad_tune, CFG, device, STAGE),
            "e424-overlapping-fit-tuning-components")
    sealed = save_selection(selected, fit, tune, CFG, device, STAGE)
    seal, states = verify_selection(selected, sealed, CFG, STAGE, fit.scope, tune.scope)
    assert seal["choices"][TRUE] == seal["choices"][CONTROL]
    assert sealed == save_selection(root / "selected-replay", fit, tune, CFG, device, STAGE)

    ranked = root / "ranked"
    rank_hash = save_rank(ranked, sealed, blind, states, CFG, device, STAGE)
    assert rank_hash == save_rank(root / "rank-replay", sealed, blind, states, CFG, device, STAGE)
    ranking_receipt = stable_json((ranked / "rank.safe.json").read_bytes())
    assert ranked.joinpath("ranking.private.npz").stat().st_mode & 0o777 == 0o600
    assert ranking_receipt["rows"] == blind.scope.questions and ranking_receipt["candidates"] == int(blind.offsets[-1])
    with np.load(ranked / "ranking.private.npz", allow_pickle=False) as arrays:
        offsets, scores, rank_order = (arrays[name] for name in ("candidate_indptr", "scores", "ranked_ordinals"))
    assert scores.shape == rank_order.shape == (1 + 4 * len(CFG.seeds), blind.offsets[-1])
    for rec, logit, ranking in zip(ranking_receipt["arms"], scores, rank_order):
        assert np.array_equal(stable_ranks(logit, offsets), ranking)
        if rec["arm"] == PRIOR:
            for reference in np.unique(blind.kref):
                for kind in (0, 1):
                    selected_indices = logit[(blind.kref == reference) & (blind.kinds == kind)]
                    assert len(np.unique(selected_indices.view(np.uint32))) <= 1
    # Same scores and stable native ordinal ties also replay through an independent list sort.
    for values, ranking in zip(scores, rank_order):
        for start, end in zip(offsets[:-1], offsets[1:]):
            observed = ranking[start:end].tolist()
            assert observed == sorted(range(end - start), key=lambda i: (-float(values[start + i]), i))
    labelled_blind = replace(blind, supports=generated_gold)
    baseline = metrics(labelled_blind, scores[0])["complete_at_3"]
    learned = [metrics(labelled_blind, array)["complete_at_3"] for array in scores[1:1 + len(CFG.seeds)]]
    assert min(learned) > baseline
    rejects(lambda: save_rank(root / "invalid-rank", sealed, labelled_blind, states, CFG, device, STAGE),
            "e424-nonblind-input")
    rejects(lambda: bundle(*fit_input[:-2], "f" * 64, fit_input[-1]), "artifact-hash-or-size")
    extra = blind_input[0] / "owner-labels.safe.json"
    write_new(extra, b"forbidden")
    rejects(lambda: bundle(*blind_input), "e424-physical-role-bundle")
    extra.unlink()
    victim = sorted((selected / "checkpoints").iterdir())[0]
    with victim.open("ab") as stream:
        stream.write(b"tampered")
    rejects(lambda: verify_selection(selected, sealed, CFG, STAGE, fit.scope, tune.scope), "artifact-hash-or-size")
    assert not (root / "invalid-rank").exists()
    return {"study": "kam-e424-generated-fit-rank-qualification-v1",
            "bit_exact_same_device_fit_rank_replay": True, "complete_denominator": True,
            "device": device, "overlapping_component_stops": True,
            "generated_true_min_complete_at_3": min(learned),
            "generated_frozen_complete_at_3": baseline, "native_data_opened": False,
            "per_type_null_cardinality": True, "query_blind_repeat_bits": True,
            "stable_ordinals_independent_sort": True, "tampered_checkpoint_stops": True,
            "wrong_role_hash_and_extra_label_stops": True, "rows": blind.scope.questions}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    with TemporaryDirectory() as path:
        print(encode(check(Path(path).resolve(), args.device)).decode("ascii"), end="")
