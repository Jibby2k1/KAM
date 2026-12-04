"""Authenticate every complete 2Wiki fit before opening the isolated owner grader."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import file_digest
import json
import os
from pathlib import Path
import re

import numpy as np

import native_contract as spec


METRICS = ("gold_vs_null_auc", "gold_vs_foil_auc", "null_vs_foil_auc", "gold_minus_null_auc_against_same_foil",
           "gold_vs_other_legal_auc", "gold_shortlist_hit_fraction", "null_shortlist_hit_fraction",
           "gold_minus_null_shortlist_hit_fraction", "gold_vs_null_tie_fraction", "strict_both_order_accuracy",
           "presentation_accuracy", "gold_margin_logits")
FIT_LABELS = (*map(str, spec.SEEDS), "paired_fits_mean")


def admit_handoffs(first, replica, pin):
    for root in (first, replica):
        for path in (root, root / "worker", root / "owner"):
            spec.owner_dir(path)
    spec.require(not first.samefile(replica), "panel handoffs must be physically separate")
    for name in ("handoff.safe.json", "worker/wire.private.json", "owner/orientation.private.json"):
        spec.require(not (first / name).samefile(replica / name), "replica panel members may not be hard links")
    raw = spec.signed(first / "handoff.safe.json", pin)
    spec.require(raw == spec.signed(replica / "handoff.safe.json", pin), "independent panel release bytes differ")
    handoff = json.loads(raw)
    spec.require(set(handoff) == {"study", "preflight_sha256", "selection_lock_sha256", "scope", "wire_sha256",
                                  "owner_sha256", "model_executed", "worker_contains_role_or_gold_labels"}
                 and handoff["study"] == spec.HANDOFF and handoff["model_executed"] is False
                 and handoff["worker_contains_role_or_gold_labels"] is False, "the blind release does not have the registered scope")
    scope = handoff["scope"]
    counts = scope["pure_components_after_audit"]
    spec.require(scope["pure_components_before_audit"] == spec.EXPECTED_MAX and set(counts) == set(spec.COHORTS)
                 and all(type(v) is int for v in counts.values()) and counts == spec.FROZEN_COUNTS,
                 "released independent source does not have the exact frozen component roster")
    worker = spec.signed(first / "worker/wire.private.json", handoff["wire_sha256"], private=True)
    repeat = spec.signed(replica / "worker/wire.private.json", handoff["wire_sha256"], private=True)
    spec.require(worker == repeat, "independent blind tape bytes differ")
    wire = json.loads(worker)
    widths = spec.check_wire(wire)
    spec.require(wire["preflight_sha256"] == handoff["preflight_sha256"]
                 and wire["selection_lock_sha256"] == handoff["selection_lock_sha256"]
                 and len(widths) == 2 * sum(counts.values()), "the blind tape does not bind all registered confirmed families")
    return handoff, wire, widths


def signed_accounting(path, pin, job):
    """Require the independently saved one-task sacct accounting line."""
    fields = spec.signed(path, pin).decode("utf-8").strip().splitlines()
    spec.require(len(fields) == 1, "accounting needs one external final allocation row")
    columns = fields[0].split("|")
    spec.require(len(columns) == 6, "wrong accounting fields")
    actual, state, exit_code, tres, account, partition = columns
    resources = dict(item.split("=", 1) for item in tres.split(","))
    gpu = {key: value for key, value in resources.items() if key == "gres/gpu" or key.startswith("gres/gpu:")}
    spec.require(actual == job and spec.JOB.fullmatch(actual) and state == "COMPLETED" and exit_code == "0:0"
                 and bool(gpu) and all(value == "1" for value in gpu.values()) and len(gpu) <= 2
                 and bool(re.fullmatch(r"[A-Za-z0-9_.-]+", account))
                 and bool(re.fullmatch(r"[A-Za-z0-9_.-]+", partition)),
                 "external job accounting does not attest one completed native GPU task")
    return {"job_id": job, "account": account, "partition": partition, "accounting_sha256": pin}


def verify_report(report, seed, job, handoff, wire, widths, authority, protocol_pin, manifest_pin):
    expected = spec.common_receipt(seed, wire, handoff["wire_sha256"], protocol_pin, manifest_pin, widths)
    spec.require(set(report) == set(expected) | {"job_id", "array_job_id", "states"}
                 and all(spec.canon(report[k]) == spec.canon(v) for k, v in expected.items())
                 and report["job_id"] == job and type(report["array_job_id"]) is str
                 and spec.JOB.fullmatch(report["array_job_id"]), "terminal worker integrity, job or parity commitment differs")
    expected_fits = authority["fits"][str(seed)]
    spec.require(set(report["states"]) == set(spec.ARMS), "wrong fixed arm roster")
    found = {}
    for arm in spec.ARMS:
        ages = report["states"][arm]
        spec.require(set(ages) == set(map(str, spec.AGES)), "wrong fixed update roster")
        for age in spec.AGES:
            row = ages[str(age)]
            spec.require(set(row) == {"adapter_sha256", "tape_sha256"}
                         and row["adapter_sha256"] == expected_fits[arm]["checkpoints"][str(age)]
                         and type(row["tape_sha256"]) is str and spec.HEX.fullmatch(row["tape_sha256"]),
                         "unexpected checkpoint or private score tape pin")
            found[arm, age] = row["tape_sha256"]
    return found


def open_tape(path, pin):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as inp:
        spec.file_kind(os.fstat(inp.fileno()), private=True)
        spec.require(file_digest(inp, "sha256").hexdigest() == pin, "private native array SHA-256 differs")
        inp.seek(0)
        with np.load(inp, allow_pickle=False) as loaded:
            spec.require(len(loaded.files) == 4 and set(loaded.files) == {"offsets", "scores", "top", "logits"},
                         "private tape NPZ keys differ")
            return {key: loaded[key] for key in loaded.files}


def validate_tape(arrays, widths):
    offsets = np.concatenate(([0], np.cumsum(widths, dtype=np.int64)))
    n, k, layers, heads = len(widths), spec.TOP_K, len(spec.LAYERS), spec.HEADS
    axes = {"offsets": ((n + 1,), np.int32), "scores": ((offsets[-1], layers, heads), np.float32),
            "top": ((n, layers, heads, k), np.int16), "logits": ((n, 2), np.float32)}
    spec.require(set(arrays) == set(axes) and all(arrays[name].shape == size and arrays[name].dtype == word
                                               for name, (size, word) in axes.items()), "native array shape or word type differs")
    spec.require(np.array_equal(arrays["offsets"], offsets) and np.isfinite(arrays["scores"]).all()
                 and np.isfinite(arrays["logits"]).all(), "native legal key or output words are incomplete")
    for index, (start, stop) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
        scores, top = arrays["scores"][start:stop], arrays["top"][index]
        width = stop - start
        spec.require(np.all(top >= 0) and np.all(top < width) and np.all(np.diff(np.sort(top, axis=-1), axis=-1) > 0),
                     "observed physical shortlist contains out-of-range or repeated keys")
        selected = np.take_along_axis(scores.transpose(1, 2, 0), top, axis=-1)
        extrema = np.partition(scores, width - k, axis=0)[-k:]
        spec.require(np.array_equal(np.sort(selected, axis=-1), np.sort(extrema.transpose(1, 2, 0), axis=-1)),
                     "native shortlist is outside the exact highest represented four scores")


def admit_all_tapes(references, handoff, wire, widths, authority, protocol_pin, manifest_pin):
    tapes, known_jobs, admissions = {}, set(), {}
    spec.require(len(references) == len(spec.SEEDS), "exactly three externally attested fit jobs are required")
    for seed_word, directory, receipt_pin, job, account_file, account_pin in references:
        spec.require(seed_word.isdigit() and int(seed_word) in spec.SEEDS and job not in known_jobs,
                     "duplicated job or unknown fixed fit")
        seed = int(seed_word)
        directory = Path(directory)
        spec.owner_dir(directory)
        spec.require(directory.name == f"twowiki-native-{seed}" and seed not in admissions,
                     "the fixed fit needs its separately sealed native directory")
        attestation = signed_accounting(Path(account_file), account_pin, job)
        report = spec.read_json(directory / "receipt.safe.json", receipt_pin)
        validated = verify_report(report, seed, job, handoff, wire, widths, authority, protocol_pin, manifest_pin)
        known_jobs.add(job)
        admissions[seed] = {**attestation, "terminal_sha256": receipt_pin}
        for (arm, age), digest in validated.items():
            arrays = open_tape(directory / f"{arm}-{age}.private.npz", digest)
            validate_tape(arrays, widths)
            tapes[seed, arm, age] = arrays
    spec.require(set(tapes) == {(seed, arm, age) for seed in spec.SEEDS for arm in spec.ARMS for age in spec.AGES},
                 "no partial fit panel may be graded")
    return tapes, admissions


def owner_masks(first, replica, handoff, wire):
    digest = handoff["owner_sha256"]
    path = Path("owner/orientation.private.json")
    raw = spec.signed(first / path, digest, private=True)
    spec.require(raw == spec.signed(replica / path, digest, private=True), "independent owner orientation bytes differ")
    sheet = json.loads(raw)
    spec.require(set(sheet) == {"study", "preflight_sha256", "selection_lock_sha256", "precision_protocol_sha256",
                               "wire_sha256", "rows"} and sheet["study"] == spec.OWNER
                 and sheet["precision_protocol_sha256"] == spec.PRECISION_SHA256
                 and all(sheet[name] == handoff[name] for name in ("wire_sha256", "preflight_sha256", "selection_lock_sha256"))
                 and len(sheet["rows"]) == len(wire["rows"]), "private grader does not bind the exact all-case blind tape")
    families, cohorts, orientation, masks = set(), [], [], []
    for transport, owner in zip(wire["rows"], sheet["rows"], strict=True):
        spec.require(set(owner) == {"id", "family", "cohort", "orders"} and owner["id"] == transport["id"]
                     and type(owner["family"]) is str and spec.HEX.fullmatch(owner["family"]) and owner["family"] not in families
                     and owner["cohort"] in spec.COHORTS and len(owner["orders"]) == 2,
                     "private orientation order, duplicate family or stratum drift")
        families.add(owner["family"])
        cohorts.append(owner["cohort"])
        keys, selected_words = [], []
        for tokens, view in zip(transport["presentations"], owner["orders"], strict=True):
            spec.require(set(view) == {"gold_option", "mask"} and type(view["gold_option"]) is int and view["gold_option"] in (0, 1)
                         and set(view["mask"]) == set(spec.SPANS), "the private presentation lacks a sealed answer or role")
            keys.append(view["gold_option"])
            seen, view_words, view_masks = set(), [], []
            for name in spec.SPANS:
                offsets = view["mask"][name]
                spec.require(type(offsets) is list and len(offsets) >= 4
                             and all(type(i) is int and len(spec.HEADER) <= i < len(tokens) - len(spec.SUFFIX) for i in offsets)
                             and offsets == sorted(set(offsets)) and seen.isdisjoint(offsets),
                             "registered source mask overlaps, is truncated or points outside native visible words")
                seen.update(offsets)
                view_words.append([tokens[i] for i in offsets])
                view_masks.append(np.asarray(offsets, dtype=np.int64))
            selected_words.append(view_words)
            masks.append(tuple(view_masks))
        spec.require(keys[0] == 1 - keys[1] and selected_words[0] == selected_words[1],
                     "mirrored source payload or private correct-option parity differs")
        orientation.extend(keys)
    spec.require({cohort: cohorts.count(cohort) for cohort in spec.COHORTS}
                 == handoff["scope"]["pure_components_after_audit"], "owner role counts differ from source capacity")
    return np.asarray(cohorts), np.asarray(orientation), masks


def rank_words(positive, negative):
    """Sum exact win/tie counts over equal-support-size represented head rows."""
    wins, ties, total = 0, 0, 0
    for i in range(positive.shape[1]):
        p = positive[:, i]
        n = np.sort(negative[:, i])
        left = np.searchsorted(n, p, side="left")
        right = np.searchsorted(n, p, side="right")
        wins += int(left.sum())
        ties += int((right - left).sum())
        total += len(p) * len(n)
    spec.require(total > 0, "a rank comparison lost all legal token pairs")
    return (2 * wins + ties) / (2 * total), ties / total


def geometry(scores, selected, masks):
    gold, foil, null = masks
    flat = scores.reshape(len(scores), -1)
    others = np.ones(len(scores), dtype=bool)
    others[gold] = False
    direct, ties = rank_words(flat[gold], flat[null])
    gold_foil, _ = rank_words(flat[gold], flat[foil])
    null_foil, _ = rank_words(flat[null], flat[foil])
    global_auc, _ = rank_words(flat[gold], flat[others])
    gold_hit = np.isin(selected, gold).any(axis=-1).mean()
    null_hit = np.isin(selected, null).any(axis=-1).mean()
    return (direct, gold_foil, null_foil, gold_foil - null_foil, global_auc, gold_hit, null_hit, gold_hit - null_hit, ties)


def family_values(tape, orientation, masks):
    offsets, selected = tape["offsets"], tape["top"]
    by_view = [geometry(tape["scores"][begin:end], top, mask) for begin, end, top, mask
               in zip(offsets[:-1], offsets[1:], selected, masks, strict=True)]
    paired_geometry = np.asarray(by_view, dtype=np.float64).reshape(-1, 2, len(METRICS) - 3).mean(axis=1)
    raw = tape["logits"].astype(np.float64)
    mod = (raw[:, 1] - raw[:, 0]) * (2 * orientation - 1)
    signed = mod.reshape(-1, 2)
    strict = (signed > 0).all(axis=1)
    view_accuracy = (signed > 0).mean(axis=1)
    return np.column_stack((paired_geometry, strict, view_accuracy, signed.mean(axis=1)))


def estimate(values, cohorts, count=spec.DRAW_COUNT):
    fixed_shape = (len(spec.SEEDS), len(spec.ARMS), len(spec.AGES), len(cohorts), len(METRICS))
    spec.require(values.shape == fixed_shape and np.isfinite(values).all(), "incomplete fixed fit/arm/age/cohort measurement axes")
    base = values[:, 1, 0] - values[:, 0, 0]
    late = values[:, 1, -1] - values[:, 0, -1]
    contrasts = {"age_64_silu_minus_linear": base, "age_256_silu_minus_linear": late,
                 "endpoint_interaction": (values[:, 1, -1] - values[:, 1, 0]) - (values[:, 0, -1] - values[:, 0, 0])}
    generator = np.random.Generator(np.random.PCG64(spec.DRAW_SEED))
    result = {}
    for cohort in ("unlinked", "linked"):
        subset = np.flatnonzero(cohorts == cohort)
        n = len(subset)
        if n == 0:
            result[cohort] = {"families": 0, "trajectories": None, "contrasts": None}
            continue
        draws = generator.choice(subset, size=(count, n))
        fixed = values[..., subset, :]
        per_fit = np.concatenate((fixed, fixed.mean(axis=0, keepdims=True)), axis=0)
        summary = per_fit.mean(axis=-2)
        strict_i = METRICS.index("strict_both_order_accuracy")
        traj = {}
        for f, fit in enumerate(FIT_LABELS):
            traj[fit] = {}
            for a, arm in enumerate(spec.ARMS):
                traj[fit][arm] = {}
                for t, age in enumerate(spec.AGES):
                    numbers = dict(zip(METRICS, summary[f, a, t].tolist(), strict=True))
                    if f < len(spec.SEEDS):
                        numbers["strict_both_order_correct_families"] = int(per_fit[f, a, t, :, strict_i].sum())
                    traj[fit][arm][str(age)] = numbers
        intervals = {}
        for label, scores in contrasts.items():
            stacked = np.concatenate((scores, scores.mean(axis=0, keepdims=True)), axis=0)
            means = stacked[:, subset].mean(axis=1)
            sampled = np.concatenate([stacked[:, draws_chunk].mean(axis=2)
                                      for draws_chunk in np.array_split(draws, 40) if len(draws_chunk)], axis=1)
            limits = np.quantile(sampled, (.025, .975), axis=1)
            intervals[label] = {fit: {measure: {"mean": float(means[i, k]), "paired_component_95_interval": limits[:, i, k].tolist()}
                                      for k, measure in enumerate(METRICS)} for i, fit in enumerate(FIT_LABELS)}
        result[cohort] = {"families": n, "trajectories": traj, "contrasts": intervals}
    return result


def reduction(args):
    spec.owner_dir(args.out.parent)
    spec.check_protocol(args.source_manifest.parent, args.protocol, args.protocol_sha256)
    spec.signed(args.source_manifest, args.source_manifest_sha256, bytes_out=False)
    authority = spec.fit_authority(args.fit_authority)
    bundle, replica, pin = Path(args.panel[0]), Path(args.panel[1]), args.panel[2]
    handoff, wire, widths = admit_handoffs(bundle, replica, pin)
    # All worker accounts, terminal receipts, fit pins and native arrays are validated before
    # the owner grading files are read. A partial cohort has no published decision.
    tapes, admissions = admit_all_tapes(args.fit, handoff, wire, widths, authority,
                                       args.protocol_sha256, args.source_manifest_sha256)
    cohorts, orientation, masks = owner_masks(bundle, replica, handoff, wire)
    values = np.array([[[family_values(tapes.pop((seed, arm, age)), orientation, masks) for age in spec.AGES]
                        for arm in spec.ARMS] for seed in spec.SEEDS])
    statistics = estimate(values, cohorts)
    primary = statistics["unlinked"]["contrasts"]["endpoint_interaction"]["paired_fits_mean"]["gold_vs_null_auc"]
    lo, hi = primary["paired_component_95_interval"]
    decisions = {"directional_positive": lo > 0, "excludes_positive_target": hi < spec.TARGET,
                 "positive_target_lower_bound": lo >= spec.TARGET}
    result = {"study": spec.RESULT, "native_protocol_sha256": args.protocol_sha256,
              "precision_protocol_sha256": spec.PRECISION_SHA256, "source_manifest_sha256": args.source_manifest_sha256,
              "handoff_sha256": pin, "worker_wire_sha256": handoff["wire_sha256"], "owner_sheet_sha256": handoff["owner_sha256"],
              "fit_authority_sha256": spec.FIT_AUTHORITY_SHA256, "geometry": spec.run_geometry(widths),
              "fixed_fits": admissions, "arms": list(spec.ARMS), "ages": list(spec.AGES), "layers": list(spec.LAYERS),
              "bootstrap": {"unit": "paired whole original source component, fixed fits", "pcg64_seed": spec.DRAW_SEED,
                            "draws_per_nonempty_cohort": spec.DRAW_COUNT, "interval": "two-sided pointwise percentile"},
              "primary_definition": "unlinked direct gold-vs-null rank, 64-to-256 change for SiLU minus the linear change",
              "primary_target_fraction": spec.TARGET, "primary": primary, "decisions": decisions,
              "statistics": statistics, "validated_view_snapshots": len(widths) * len(spec.SEEDS) * len(spec.ARMS) * len(spec.AGES),
              "independent_panel_words_exact": True, "private_rows_exported": False}
    spec.write_once(args.out, result)


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for arg in ("fit-authority", "protocol", "source-manifest", "out"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--source-manifest-sha256", required=True)
    parser.add_argument("--panel", nargs=3, required=True, metavar=("PANEL", "REPLICA", "HANDOFF_SHA"))
    parser.add_argument("--fit", nargs=6, action="append", required=True,
                        metavar=("SEED", "DIRECTORY", "TERMINAL_SHA", "JOB", "ACCOUNTING", "ACCOUNTING_SHA"))
    reduction(parser.parse_args())


if __name__ == "__main__":
    main()
