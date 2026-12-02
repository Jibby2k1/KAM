"""Owner-only two-stage Social IQa cyclic replay; no acquisition or inference."""
from argparse import ArgumentParser
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
import os
import sys

import numpy as np

import e354_readout as local

HERE = Path(__file__).resolve().parent
LOCK_SHA = "83ccb2f6f6651c65fa6af818cf0c639bd8979551b98fb0b2aed783a36de7d9f8"
PROSPECTIVE_SHA = "9f91e3f5b3180268f1f1824a9b0fa2a16bd66517415c68b595adcc1d61baacf6"
THRESHOLD_SHA = "2dfdc2de83eb2d09aa2f08417fe81435a551f5f4b153a8860db82893f5cd4621"
STUDY = "kam-e354-social-iqa-three-versus-six-v1"
PREDICT_AUTH = "owner-Social-IQa-E354-blind-prediction-seal-only"
GRADE_AUTH = "owner-Social-IQa-E354-validation-key-after-both-seals"
ROWS, GROUPS = 1954, 1930
BOOTSTRAP_DRAWS, BOOTSTRAP_SEED = 8192, 354350
TIE_BITS = np.array([1, 2, 4], dtype=np.int8)
PARENT_COMPLETE = "complete_owner_author_validation_Social_IQa_benchmark"
PARENT_SEALED = "all_seven_Social_IQa_readers_independently_sealed"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(raw):
    return sha256(raw).hexdigest()


def manifest_pin(path):
    return digest(path.read_bytes())


def pin_text(pin):
    return type(pin) is str and len(pin) == 64 and all(c in "0123456789abcdef" for c in pin)


def import_parent(folder):
    import json
    source = Path(folder).resolve()
    lock_bytes = (HERE / "OWNER_E354_LOCK.json").read_bytes()
    require(digest(lock_bytes) == LOCK_SHA, "E354_owner_source_plan_changed")
    lock = json.loads(lock_bytes)
    own = {"PROSPECTIVE_E354.md": PROSPECTIVE_SHA, "LOCK_E354.json": THRESHOLD_SHA,
           "e354_readout.py": lock["E354_frozen_arithmetic_sha256"]}
    require(all(manifest_pin(HERE / k) == v for k, v in own.items())
            and Path(local.__file__).resolve().parent == HERE, "E354_original_prospective_or_math_changed")
    for name, pin in lock["E350_code_manifests"].items():
        contents = (source / name).read_bytes()
        require(digest(contents) == pin, "E350_immutable_code_inventory_changed")
        for entry in contents.decode().splitlines():
            file_pin, base = entry.split(maxsplit=1)
            path = source / base
            require(path.resolve().parent == source and manifest_pin(path) == file_pin, "E350_parent_code_changed")
    sys.path.insert(0, str(source))
    modules = {}
    for name in ("acquire", "common", "seal", "score", "metrics"):
        module = import_module(name + "_e350")
        require(Path(module.__file__).resolve().parent == source, "E350_parent_module_shadowed")
        modules[name] = module
    from source_boundary import SourceStop
    return SimpleNamespace(**modules, SourceStop=SourceStop)


def encode_mask(mask):
    return np.asarray(mask, dtype=np.uint8).tobytes(order="C")


def multiply_ties(ties):
    return (ties.astype(np.int8) @ TIE_BITS).astype(np.uint8)


def raw_letter_coordinates(wire, metrics, n):
    keys = tuple(metrics.coordinates(n))
    require(len(wire) == len(keys), "E350_sealed_wire_count_changed")
    forms = {view: [] for view in local.ALL}
    for record, (ordinal, mode, solution) in zip(wire, keys, strict=True):
        require((record["ordinal"], record["mode"], record["solution"]) == (ordinal, mode, solution),
                "E350_sealed_wire_order_changed")
        if mode.startswith("letter-"):
            order = mode.removeprefix("letter-")
            values = record["logits"]
            require(order in forms and len(values) == 3 and len(forms[order]) == ordinal,
                    "E350_sealed_letter_layout_or_shape_changed")
            forms[order].append(values)
    require(all(len(value) == n for value in forms.values()), "E350_sealed_letter_denominator_changed")
    return forms


def partitions(same_e, same_o):
    return {"both": int(np.sum(same_e & same_o)), "even_only": int(np.sum(same_e & ~same_o)),
            "odd_only": int(np.sum(~same_e & same_o)), "neither": int(np.sum(~same_e & ~same_o))}


def rational_pair(value):
    return [value.numerator, value.denominator]


def quantiles(values, levels):
    return np.quantile(np.asarray(values, dtype=np.float64), levels, method="linear").tolist()


def compute_blind_readout(wire, metrics, n, enc):
    forms = raw_letter_coordinates(wire, metrics, n)
    float_scores, f_masks = local.float_readouts(forms)
    float_winners = {mode: np.argmax(values, axis=1) for mode, values in float_scores.items()}
    float_ties = {mode: multiply_ties(values) for mode, values in f_masks.items()}
    exact_winners = {mode: np.empty(n, dtype=np.uint8) for mode in local.MODES}
    exact_ties = {mode: np.empty(n, dtype=np.uint8) for mode in local.MODES}
    reserve, residual, residual_hash = [], [], sha256()
    for i in range(n):
        x = local.exact_row({mode: forms[mode][i] for mode in local.ALL})
        for mode, tied in x["ties"].items():
            exact_winners[mode][i] = tied[0]
            exact_ties[mode][i] = sum(1 << j for j in tied)
        residual_value = x["competitor_abs_residual_max"]
        margin_value = x["joint_reserve"]
        reserve.append(margin_value)
        residual.append(residual_value)
        residual_hash.update(enc({"ordinal": i, "center": list(map(rational_pair, x["center"])),
            "parity_residual": list(map(rational_pair, x["residual"])),
            "joint_reserve": rational_pair(margin_value), "competitor_abs_residual_max": rational_pair(residual_value)}))
    original = metrics.letters({"letter-" + order: np.asarray(forms[order], dtype=np.float64)
                                for order in local.ALL}, np.zeros(n, dtype=np.int64))
    require(np.array_equal(original["pooled"]["winner"], float_winners["six"])
            and np.array_equal(original["pooled"]["ties"], ~np.isin(float_ties["six"], TIE_BITS)),
            "E354_baseline_original_ungold_E350_decisions_changed")
    numeric = {}
    for mode in local.MODES:
        fw, ft, ew, et = float_winners[mode], float_ties[mode], exact_winners[mode], exact_ties[mode]
        numeric[mode] = {
            "float64_canonical_winner_u8_sha256": digest(encode_mask(fw)),
            "float64_tie_sets_bits_1_2_4_sha256": digest(encode_mask(ft)),
            "exact_canonical_winner_u8_sha256": digest(encode_mask(ew)),
            "exact_tie_sets_bits_1_2_4_sha256": digest(encode_mask(et)),
            "float64_tie_rows": int(np.sum(~np.isin(ft, TIE_BITS))),
            "exact_tie_rows": int(np.sum(~np.isin(et, TIE_BITS))),
            "canonical_winner_mismatches": int(np.sum(fw != ew)),
            "full_tie_set_mismatches": int(np.sum(ft != et)),
        }
    full_unique = np.isin(exact_ties["six"], TIE_BITS)
    jzero = sum(x == 0 for x, unique in zip(reserve, full_unique) if unique)
    jnegative = sum(x < 0 for x, unique in zip(reserve, full_unique) if unique)

    def agreement(winners, mask):
        same = [winners[p] == winners["six"] for p in local.TRIPLES]
        strict = [(winners[p] == winners["six"]) & np.isin(mask[p], TIE_BITS)
                  & np.isin(mask["six"], TIE_BITS) for p in local.TRIPLES]
        return {"canonical": partitions(*same), "strict_unique": partitions(*strict)}

    safe = {"pool_masks": numeric, "exact_parity_readout_sha256": residual_hash.hexdigest(),
            "exact_strict_six_view_rows": int(full_unique.sum()),
            "zero_joint_reserve_among_strict_full_rows": jzero,
            "negative_joint_reserve_among_strict_full_rows": jnegative,
            "nonpositive_joint_reserve_among_strict_full_rows": jzero + jnegative,
            "competitor_absolute_residual_max": float(max(residual)),
            "competitor_absolute_residual_quantiles_50_90_95_99": quantiles(residual, (.50,.90,.95,.99)),
            "float64_pool_agreement_partition": agreement(float_winners, float_ties),
            "exact_pool_agreement_partition": agreement(exact_winners, exact_ties),
            "independent_exact_residual_and_tie_checks": n}
    memory = {"raw": forms, "float_scores": float_scores, "float_winners": float_winners, "float_ties": float_ties,
              "exact_winners": exact_winners, "exact_ties": exact_ties}
    return safe, memory


def source_projection(parent, audit, path, *, n, group_count):
    source, pin = audit.read_doc(path, 16000, parent.common.SOURCE)
    require(source["status"] == "official_validation_prompt_source_qualified"
            and source["validation_rows"] == n and source["context_groups"] == group_count
            and source["validation_key_members_decompressed"] == source["training_members_decompressed"] == 0
            and source["dataset_official_test_opened"] is False
            and all(pin_text(source[k]) for k in ("owner_groups_sha256", "owner_opaque_archive_bundled_sha256",
                                                  "scorer_key_catalog_commitment_sha256")),
            "E350_validation_source_groups_or_key_custody_changed")
    return source, pin


def construct_prediction(args, parent, *, n=ROWS, group_count=GROUPS):
    audit, all_scores, chars, toks, confirmed = parent.seal.qualify(args)
    remote, qpin = audit.read_doc(args.qualification, 64000, args.qualification_sha256)
    enc = parent.acquire.enc
    require(enc(remote) == enc(confirmed) and digest(enc(confirmed)) == qpin
            and confirmed["status"] == PARENT_SEALED and confirmed["native_rows"] == n
            and confirmed["fully_matched_readers"] == 7 and confirmed["validation_key_accessed"] is False
            and len(confirmed["readers"]) == len(all_scores) == 7,
            "E350_blind_seven_reader_qualification_changed")
    source, spin = source_projection(parent, audit, args.source_safe, n=n, group_count=group_count)
    readers, records = [], []
    for ordinal, (identity, wire) in enumerate(zip(confirmed["readers"], all_scores, strict=True)):
        require(identity["slot"] == ordinal and all(pin_text(identity[k]) for k in
                ("terminal_sha256", "admission_sha256", "predictions_sha256")),
                "E350_checkpoint_slot_hash_bindings_changed")
        safe, memory = compute_blind_readout(wire, parent.metrics, n, enc)
        readers.append({"slot": ordinal, "model_key": identity["model_key"],
                        **{k: identity[k] for k in ("terminal_sha256", "admission_sha256", "predictions_sha256")}, **safe})
        records.append(memory)
    exact = all(not cell[key] for reader in readers for cell in reader["pool_masks"].values()
                for key in ("canonical_winner_mismatches", "full_tie_set_mismatches"))
    pred = {"study": STUDY, "status": "durable_prediction_only_masks_and_residuals",
            "prospective_sha256": PROSPECTIVE_SHA, "threshold_lock_sha256": THRESHOLD_SHA,
            "owner_source_sha256": manifest_pin(Path(__file__)), "arithmetic_source_sha256": manifest_pin(HERE / "e354_readout.py"),
            "owner_lock_sha256": LOCK_SHA,
            "E350_qualification_sha256": qpin, "E350_source_safe_sha256": spin,
            "E350_owner_context_groups_sha256": source["owner_groups_sha256"],
            "E350_source_key_catalog_commitment_sha256": source["scorer_key_catalog_commitment_sha256"],
            "E350_reader_input_receipt_sha256": confirmed["reader_receipt_sha256"],
            "E350_checkpoint_registry_sha256": confirmed["base_checkpoint_registry_sha256"],
            "E350_source_wire_sha256": confirmed["blind_wire_sha256"],
            "published_validation_rows": n, "context_components": group_count,
            "float64_and_exact_all_row_masks_match": exact, "model_views": readers,
            "fixed_balanced_triples": {"even": list(local.EVEN), "odd": list(local.ODD)},
            "author_key_opened": False, "owner_prompt_archive_read": False,
            "raw_rows_group_members_logits_or_prediction_masks_exported": False}
    return pred, (audit, confirmed, source, chars, toks, records)


def seal_durable(parent, audit, output, doc):
    audit.private_dir(output.parent)
    packet = parent.acquire.enc(doc)
    pin = parent.acquire.seal(output, packet)
    fd = os.open(output.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    observed, check = audit.read_doc(output, 2 * 1024 * 1024, pin)
    require(check == pin and parent.acquire.enc(observed) == packet, "E354_durable_receipt_readback_changed")
    return pin


def predict(args, parent, *, n=ROWS, group_count=GROUPS):
    require(args.authorization == PREDICT_AUTH, "separate_E354_prediction_only_authorization_required")
    pred, (audit, *_rest) = construct_prediction(args, parent, n=n, group_count=group_count)
    return seal_durable(parent, audit, args.output, pred)


def authenticate_completed(parent, audit, args, pred, confirmed, source, n, group_count):
    completed, pin = audit.read_doc(args.e350_completed, 2 * 1024 * 1024, args.e350_completed_sha256)
    enc = parent.acquire.enc
    require(completed["status"] == PARENT_COMPLETE and completed["study"] == parent.common.STUDY
            and completed["protocol_sha256"] == parent.common.DESIGN
            and completed["grouped_statistics_clarification_sha256"] == parent.seal.STAT
            and completed["all_seven_reader_seals_sha256"] == pred["E350_qualification_sha256"]
            and enc(completed["reader_receipts"]) == enc(confirmed) and enc(completed["source"]) == enc(source)
            and completed["validation_keys_read_owner_only"] == n and completed["training_members_decompressed"] == 0
            and completed["official_test_opened"] is False and completed["raw_rows_labels_or_logits_exported"] is False
            and pin_text(completed["exact_author_key_content_sha256"]),
            "E350_authenticated_completed_author_aggregate_required")
    metrics = completed["metrics"]
    roster = [{"seed": seed, "slots": list(pair)} for seed, pair in
              zip(parent.metrics.ADAPTER_SEEDS, parent.metrics.PAIRS, strict=True)]
    require(metrics["native_validation_rows"] == n and metrics["context_cluster_uncertainty"]["components"] == group_count
            and metrics["slot_order"] == {"untouched":0, "paired_seeds_KAM_then_dot":roster}
            and len(metrics["per_reader_in_slot_order"]) == 7 and "three_seed_model_means" in metrics,
            "E350_authenticated_completed_group_or_model_roster_changed")
    return completed, pin


def grade_source(args, parent, audit, source, chars, *, n, group_count):
    from source_boundary import AUTHOR, sealed_reader_bundle
    parent.acquire.lock()
    root = args.source
    audit.private_dir(root)
    copy, _ = source_projection(parent, audit, root / "source.safe.json", n=n, group_count=group_count)
    require(parent.acquire.enc(copy) == parent.acquire.enc(source), "E354_owner_source_differs_from_blind_receipt")
    raw = audit.read_owner(root / "original-bundle.owner.zip", AUTHOR.length, AUTHOR.sha256)
    prompts, groups, authority = sealed_reader_bundle(raw)
    require(all(source[k] == v for k, v in authority.items()) and len(prompts) == len(groups) == n,
            "E350_author_original_validation_order_changed")
    group_doc, _ = audit.read_doc(root / "validation-context-groups.owner.json", 64000, source["owner_groups_sha256"])
    require(group_doc == list(groups) and len(set(groups)) == group_count and
            [[len(v) for v in p.options] for p in prompts] == chars,
            "E350_original_group_assignments_or_candidate_geometry_changed")
    return raw, list(groups)


def replay_original_alphabetic(parent, records, label_array, orig):
    """Match the inherited letter-only reports without grading continuation data."""
    metrics, enc = parent.metrics, parent.acquire.enc
    reports = []
    for item, original in zip(records, orig["per_reader_in_slot_order"], strict=True):
        raw = {"letter-" + order: np.asarray(value, dtype=np.float64) for order, value in item["raw"].items()}
        source = metrics.letters(raw, label_array)
        p = source["pooled"]
        q = metrics.decision(item["float_scores"]["six"], label_array)
        require(all(np.array_equal(q[k], p[k]) for k in ("canonical", "strict", "ties", "winner"))
                and np.array_equal(metrics.nll(item["float_scores"]["six"], label_array), p["nll"]),
                "E354_six_view_vector_replay_changes_E350")
        orders = {
            order: {**metrics.candidate_report(view), "conditional_nll": float(view["nll"].mean()),
                    "displayed_earliest_accuracy_sensitivity": float(view["displayed_earliest"].mean())}
            for order, view in source["orders"].items()
        }
        raw_min = min(x["accuracy"] for x in orders.values())
        strict_min = min(x["strict_accuracy"] for x in orders.values())
        report = {
            "pooled": {**metrics.candidate_report(p), "conditional_nll": float(p["nll"].mean())},
            "orders_display_to_original": orders, "worst_order_accuracy": raw_min,
            "worst_accuracy_orders": [o for o in local.ALL if orders[o]["accuracy"] == raw_min],
            "worst_order_strict_accuracy": strict_min,
            "worst_strict_accuracy_orders": [o for o in local.ALL if orders[o]["strict_accuracy"] == strict_min],
            "all_six_strict_accuracy": float(source["all_six_strict"].mean()),
            "all_six_strict_correct": int(source["all_six_strict"].sum()),
        }
        require(enc(report) == enc(original["alphabetic"]), "E350_prior_complete_alphabetic_metrics_changed")
        reports.append({"alphabetic": report})
    for label, which in (("KAM", 0), ("dot", 1)):
        subset = [pair[which] for pair in metrics.PAIRS]
        calculated = metrics.mean_readers(reports, subset)["alphabetic"]
        require(enc(calculated) == enc(orig["three_seed_model_means"][label]["alphabetic"]),
                "E350_prior_family_alphabetic_metrics_changed")
    return reports


def decision_vectors(item, numeric, mode, labels):
    winner = item[numeric + "_winners"][mode]
    mask = item[numeric + "_ties"][mode]
    unique = np.isin(mask, TIE_BITS)
    return winner == labels, (winner == labels) & unique, unique


def count_correct(vectors):
    canon, strict, unique = vectors
    return {"canonical_correct": int(canon.sum()), "canonical_accuracy": float(canon.mean()),
            "strict_correct": int(strict.sum()), "strict_accuracy": float(strict.mean()),
            "tied_rows": int(np.sum(~unique))}


def score_registered_statistics(records, label_array, groups, parent, numeric_pass, *, draws=BOOTSTRAP_DRAWS):
    n, columns, local_reports, family = len(label_array), {}, [], {}
    for slot, record in enumerate(records):
        local_modes = {}
        for mode in local.MODES:
            f = decision_vectors(record, "float", mode, label_array)
            e = decision_vectors(record, "exact", mode, label_array)
            loss = parent.metrics.nll(record["float_scores"][mode], label_array)
            local_modes[mode] = (f, e, loss)
        family[slot] = {mode: (a[0].astype(np.int8), a[1].astype(np.int8), loss)
                        for mode, (a, _, loss) in local_modes.items()}
        by_mode = {}
        base_f, base_e, base_loss = local_modes["six"]
        for mode, (f, e, loss) in local_modes.items():
            safe = {"float64": {**count_correct(f), "conditional_nll": float(loss.mean())},
                    "exact_dyadic_decisions": count_correct(e)}
            if mode in local.TRIPLES:
                same = {t: record[t + "_winners"][mode] == record[t + "_winners"]["six"] for t in ("float", "exact")}
                for key, val in {
                    "agreement": same["float"],
                    "accuracy_delta": f[0].astype(np.int8) - base_f[0],
                    "strict_delta": f[1].astype(np.int8) - base_f[1],
                    "loss_delta": loss - base_loss,
                }.items():
                    columns[(slot, mode, key)] = val
                clean = f[2] & base_f[2]
                safe.update({"float64_winner_agreement_count": int(same["float"].sum()),
                             "exact_dyadic_winner_agreement_count": int(same["exact"].sum()),
                             "strict_winner_agreement_count": int(np.sum(same["float"] & clean)),
                             "exact_dyadic_strict_winner_agreement_count": int(np.sum(same["exact"] & e[2] & base_e[2])),
                             "accuracy_change_exact_dyadic": float(e[0].mean() - base_e[0].mean()),
                             "strict_change_exact_dyadic": float(e[1].mean() - base_e[1].mean()),
                             "both_unique_tie_censored": {
                                 "rows": int(clean.sum()),
                                 "accuracy_change": float(f[0][clean].mean() - base_f[0][clean].mean()) if clean.any() else None,
                             }})
            by_mode[mode] = safe
        local_reports.append({"slot": slot, "views": by_mode})

    by_architecture = {}
    metric_names = ("canonical_accuracy", "strict_accuracy", "conditional_nll")
    for mode in local.MODES:
        by_architecture[mode] = {}
        for i, name in enumerate(metric_names):
            all_seeds = [family[a][mode][i] - family[b][mode][i] for a,b in parent.metrics.PAIRS]
            key = ("architecture", mode, name)
            columns[key] = np.stack(all_seeds, axis=1).mean(axis=1)
            by_architecture[mode][name] = {"KAM_minus_dot_by_seed": {
                str(seed): float(effect.mean()) for seed, effect in zip(parent.metrics.ADAPTER_SEEDS, all_seeds, strict=True)
            }}
    names = list(columns)
    point, distribution = local.matched_group_bootstrap(np.column_stack([columns[key] for key in names]), groups,
        draws=draws, seed=BOOTSTRAP_SEED)
    by_index = {k: i for i, k in enumerate(names)}
    intervals95 = np.quantile(distribution, (.025, .975), axis=0, method="linear").T
    intervals90 = np.quantile(distribution, (.05, .95), axis=0, method="linear").T
    gate_rows = {}
    for slot, reader in enumerate(local_reports):
        for mode in local.TRIPLES:
            idx = {k: by_index[(slot, mode, k)] for k in ("agreement", "accuracy_delta", "strict_delta", "loss_delta")}
            ag, acc, strict, nll = (idx[k] for k in ("agreement", "accuracy_delta", "strict_delta", "loss_delta"))
            c = reader["views"][mode]
            c.update({
                "float64_canonical_winner_agreement_rate": float(point[ag]),
                "float64_agreement_paired_cluster_interval_95": intervals95[ag].tolist(),
                "float64_accuracy_change": float(point[acc]),
                "float64_accuracy_change_paired_cluster_equivalence_interval_90": intervals90[acc].tolist(),
                "float64_strict_accuracy_change": float(point[strict]),
                "float64_strict_accuracy_change_paired_cluster_interval_95": intervals95[strict].tolist(),
                "float64_conditional_nll_change": float(point[nll]),
                "float64_conditional_nll_change_paired_cluster_interval_95": intervals95[nll].tolist(),
            })
            gate_rows[(slot, mode)] = (float(point[ag]), *intervals95[ag].tolist(), *intervals90[acc].tolist())
    promoted, gate_flags = local.joint_gate(gate_rows, numeric_invariants_pass=numeric_pass)
    for key in by_index:
        if key[0] == "architecture":
            _, mode, name = key
            i = by_index[key]
            by_architecture[mode][name].update({"equal_weight_point_KAM_minus_dot": float(point[i]),
                                                "fixed_seed_paired_cluster_interval_95": intervals95[i].tolist()})
    for slot, reader in enumerate(local_reports):
        for mode in local.TRIPLES:
            reader["views"][mode]["cell_quality_gates_pass"] = gate_flags[(slot, mode)]
    return {"native_validation_rows": n, "context_components": len(set(groups)), "draws": draws,
            "PCG64_seed": BOOTSTRAP_SEED, "denominator": "resampled_rows_with_multiplicity",
            "all_fourteen_cell_gates_pass_nominally": all(gate_flags.values()),
            "passed_checkpoint_parity_cells": sum(gate_flags.values()), "registered_joint_quality_gate_passes": promoted,
            "decision": ("numerical_diagnostic_only" if not numeric_pass else
                         "registered_agreement_and_equivalence_supported" if promoted else
                         "registered_joint_reduction_quality_not_established"),
            "checkpoint_slots": local_reports, "descriptive_matched_seed_contrasts": by_architecture}


def grade(args, parent, *, n=ROWS, group_count=GROUPS, draws=BOOTSTRAP_DRAWS, source_loader=grade_source):
    require(args.authorization == GRADE_AUTH, "separate_E354_validation_key_authorization_required")
    enc = parent.acquire.enc
    pred, (audit, confirmed, source, chars, _toks, records) = construct_prediction(
        args, parent, n=n, group_count=group_count)
    audit.private_dir(args.output.parent)
    require(not args.output.exists() and not args.output.is_symlink(), "E354_fresh_output_before_key_release_required")
    committed, prediction_pin = audit.read_doc(args.prediction, 2 * 1024 * 1024, args.prediction_sha256)
    require(enc(pred) == enc(committed) and digest(enc(pred)) == prediction_pin
            and committed["author_key_opened"] is False and committed["owner_prompt_archive_read"] is False,
            "E354_durable_prediction_only_receipt_must_replay_exactly")
    completed, full_pin = authenticate_completed(parent, audit, args, pred, confirmed, source, n, group_count)
    archive, groups = source_loader(args, parent, audit, source, chars, n=n, group_count=group_count)
    labels, key_pin = parent.score.open_key(archive, source["scorer_key_catalog_commitment_sha256"])
    require(key_pin == completed["exact_author_key_content_sha256"] and len(labels) == n and
            all(type(y) is int and y in local.CANDIDATES for y in labels) and len(groups) == n,
            "E350_author_validation_key_parity_or_count_changed")
    label_array = np.asarray(labels, dtype=np.int64)
    original = completed["metrics"]
    require(original["official_class_counts_original_0_to_2"] == np.bincount(label_array, minlength=3).tolist(),
            "E350_author_validation_class_counts_changed")
    replay_original_alphabetic(parent, records, label_array, original)
    stats = score_registered_statistics(records, label_array, groups, parent,
        pred["float64_and_exact_all_row_masks_match"], draws=draws)
    result = {"study": STUDY, "status": "complete_owner_aggregate_only_Social_IQa_cyclic_replay",
              "prospective_sha256": PROSPECTIVE_SHA, "owner_lock_sha256": LOCK_SHA,
              "E354_prediction_only_receipt_sha256": prediction_pin, "E350_completed_aggregate_sha256": full_pin,
              "E350_inherited_six_view_letter_and_per_order_report_exact_slots": 7,
              "E350_inherited_six_view_family_report_exact_families": 2,
              "E350_key_sha256_exact": True, "validation_keys_read_owner_only": n,
              "numeric_invariants_pass": pred["float64_and_exact_all_row_masks_match"],
              "official_test_or_train_member_opened": False, "raw_rows_labels_logits_group_members_exported": False,
              "latency_or_GPU_time_measured": False, "fixed_quality_replay_only": True, "statistics": stats}
    return seal_durable(parent, audit, args.output, result)


def add_shared_options(parser):
    for name in ("e350-root", "piqa", "piqa-audit", "e314", "e334", "results", "inference",
                 "qualification", "source-safe", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    for key in ("qualification-sha256", "authorization"):
        parser.add_argument("--" + key, required=True)


def main():
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="phase", required=True)
    p = sub.add_parser("predict", help="seal only prediction masks; no source archive accepted")
    g = sub.add_parser("grade", help="verify prediction and completed parent seals before author-key release")
    add_shared_options(p)
    add_shared_options(g)
    for key in ("prediction", "e350-completed", "source"):
        g.add_argument("--" + key, type=Path, required=True)
    for key in ("prediction-sha256", "e350-completed-sha256"):
        g.add_argument("--" + key, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    try:
        identity = PREDICT_AUTH if args.phase == "predict" else GRADE_AUTH
        require(args.authorization == identity, "E354_exact_phase_authorization_required")
        require(pin_text(args.qualification_sha256), "E350_qualification_SHA_required")
        if args.phase == "grade":
            require(pin_text(args.prediction_sha256) and pin_text(args.e350_completed_sha256),
                    "E354_and_E350_separate_seal_hashes_required")
        parent = import_parent(args.e350_root)
        try:
            pin = (predict if args.phase == "predict" else grade)(args, parent)
        except parent.SourceStop as error:
            raise ValueError("inherited_E350_owner_boundary_stopped") from error
        print(pin)
    except (ValueError, OSError, TypeError, KeyError, RuntimeError, ImportError):
        raise SystemExit("E354 stopped at the authenticated owner-inference boundary.") from None


if __name__ == "__main__":
    main()
