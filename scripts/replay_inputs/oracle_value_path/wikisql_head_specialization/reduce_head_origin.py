"""Reduce sealed WikiSQL stock head profiles by whole-family paired inference."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import fsum
import os
from pathlib import Path
import re
import stat
from tempfile import NamedTemporaryFile

import numpy as np


STUDY = "kam-wikisql-head-origin-owner-v1"
WORKER_STUDY = "kam-wikisql-head-origin-stock-worker-v1"
PROTOCOL_PIN = "b75774ffc56d749ee2abe736d0ed8b9b3dafb7719323f021644bf7067bec9975"
HEAD_SELECTION_PIN = "d3e900d8233a5a4e1bcbb47758e339ac45b296ab49644b8953debfee8ad0ebde"
CHECKPOINT_AUTHORITY_PIN = "eea8cbc213e91a29abd55ed75bc4ecce842642a29c25d8f470393403d04214bf"
SEEDS = (731201, 731211, 731221)
LAYERS = (9, 10, 11, 12)
FAMILIES, HEADS, KV_HEADS = 48, 32, 8
HEADS_PER_GROUP = HEADS // KV_HEADS
DRAWS, BOOTSTRAP_SEED, MIN_EFFECT = 20_000, 901232, .05
FIELDS = ("projected_energy", "source_mass")
ARCHIVE_FIELDS = (*FIELDS, "pre_norm", "post_norm")
FITS = ("parent", "endpoint")
ROUNDING_RTOL = 64 * np.finfo(np.float64).eps
HEX = re.compile(r"[0-9a-f]{64}\Z")
JOB = re.compile(r"[1-9][0-9]*\Z")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def top_two(energy):
    """Choose the highest-energy distinct-group pair, with lower-index ties."""
    shape = energy.shape[:-1]
    by_group = energy.reshape(*shape, KV_HEADS, HEADS_PER_GROUP)
    head_in_group = np.argmax(by_group, axis=-1)
    head = head_in_group + HEADS_PER_GROUP * np.arange(KV_HEADS)
    best_in_group = np.take_along_axis(by_group, head_in_group[..., None], axis=-1)[..., 0]
    best_groups = np.argsort(-best_in_group, axis=-1, kind="stable")[..., :2]
    chosen = np.take_along_axis(head, best_groups, axis=-1)
    selected = np.take_along_axis(best_in_group, best_groups, axis=-1).sum(axis=-1)
    return chosen, selected


def concentration(energy):
    energy = np.asarray(energy, dtype=np.float64)
    require(energy.ndim >= 1 and energy.shape[-1] == HEADS
            and np.isfinite(energy).all() and np.all(energy >= 0), "invalid head energies")
    selected = top_two(energy)[1]
    total = energy.sum(axis=-1)
    require(np.isfinite(total).all(), "total projected head energy overflowed")
    share = np.divide(selected, total, out=np.zeros_like(total), where=total > 0)
    require(np.all(share <= 1 + 2 * np.finfo(np.float64).eps), "the distinct-group share exceeded the total energy")
    return share, total


def paired_primary(parent, endpoint):
    require(parent.shape == endpoint.shape == (FAMILIES, len(SEEDS), len(LAYERS)),
            "the primary needs 48 families paired over the three fixed fits and four blocks")
    difference = endpoint - parent
    by_seed = difference.mean(axis=(0, 2))
    by_family = difference.mean(axis=(1, 2))
    mean = float(by_family.mean())
    # One index draw supplies every fit and every block of a family jointly.
    chosen = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED)).integers(FAMILIES, size=(DRAWS, FAMILIES))
    low, high = np.quantile(by_family[chosen].mean(axis=1), [.025, .975]).tolist()
    checks = {"mean_at_least_0p05": mean >= MIN_EFFECT,
              "lower_95_bound_positive": low > 0,
              "positive_in_all_fixed_fits": bool((by_seed > 0).all())}
    return {"mean": mean, "paired_95_interval": [low, high],
            "mean_by_fit": dict(zip(map(str, SEEDS), by_seed.tolist(), strict=True)),
            "mean_by_block": dict(zip(map(str, LAYERS), difference.mean(axis=(0, 1)).tolist(), strict=True)),
            "decision": "material_increase" if all(checks.values()) else "misses_registered_threshold",
            "checks": checks}


def panel_summary(energy, mass):
    """Average shares per family/block, then report energies and locations separately."""
    if energy.ndim == 3:
        energy, mass = energy[:, None, ...], mass[:, None, ...]
    require(energy.shape == mass.shape and energy.shape[0] == FAMILIES
            and energy.shape[2:] == (len(LAYERS), HEADS), "unexpected family/fit/block/head panel dimensions")
    share, total = concentration(energy)
    return {"mean_energy_share": float(share.mean()), "mean_total_projected_energy": float(total.mean()),
            "mean_source_mass_over_query_heads": float(mass.mean()),
            "zero_total_family_fit_blocks": int((total == 0).sum()), "family_fit_blocks": int(total.size),
            "by_block": {str(layer): {"mean_energy_share": float(share[:, :, j].mean()),
                                      "mean_total_projected_energy": float(total[:, :, j].mean()),
                                      "mean_source_mass_over_query_heads": float(mass[:, :, j].mean()),
                                      "zero_total_family_fit_blocks": int((total[:, :, j] == 0).sum()),
                                      "family_fit_blocks": int(total[:, :, j].size)}
                         for j, layer in enumerate(LAYERS)}}


def aggregate_locations(means, masses):
    """Nominate locations descriptively from mean raw energy, separately from family shares."""
    heads, _ = top_two(means)
    return {str(layer): {"query_heads_zero_based": sorted(pair.tolist()) if np.any(means[i]) else [],
                         "projected_energy_per_head": [float(means[i, j]) for j in sorted(pair)] if np.any(means[i]) else [],
                         "source_mass_per_head": [float(masses[i, j]) for j in sorted(pair)] if np.any(means[i]) else []}
            for i, (layer, pair) in enumerate(zip(LAYERS, heads, strict=True))}


def shared_locations(*locations):
    counts = {str(layer): len(set.intersection(*(set(state[str(layer)]["query_heads_zero_based"]) for state in locations)))
              for layer in LAYERS}
    return {"total": sum(counts.values()), "by_block": counts}


def analyze(fits, untouched, aggregates):
    matrices = {name: tuple(np.stack([fits[k][name][j] for k in SEEDS], axis=1) for j in range(len(FIELDS)))
                for name in FITS}
    parent, endpoint = (concentration(matrices[name][0])[0] for name in FITS)
    result = {"primary_endpoint_minus_parent": paired_primary(parent, endpoint)}
    base_locations = aggregate_locations(*aggregates["untouched"])
    summaries = {"untouched": panel_summary(*untouched) | {"aggregate_locations_by_block": base_locations}}
    multi_locations = {}
    for name in FITS:
        locations = {str(seed): aggregate_locations(*aggregates[seed][name]) for seed in SEEDS}
        multi_locations[name] = locations
        summaries[name] = {
            "pooled": panel_summary(*matrices[name]),
            "by_fit": {str(seed): panel_summary(*fits[seed][name]) | {"aggregate_locations_by_block": locations[str(seed)]}
                       for seed in SEEDS},
            "shared_locations_all_fits": shared_locations(*locations.values()),
        }
    result["states"] = summaries
    result["location_comparisons_by_fit"] = {
        str(seed): {"parent_vs_untouched": shared_locations(multi_locations["parent"][str(seed)], base_locations),
                    "endpoint_vs_untouched": shared_locations(multi_locations["endpoint"][str(seed)], base_locations),
                    "endpoint_vs_parent": shared_locations(multi_locations["endpoint"][str(seed)],
                                                          multi_locations["parent"][str(seed)])}
        for seed in SEEDS}
    return result


TOKENIZER_PIN = "c05a3c2174e9edd5be19dc5a0748c42a9037bec2811ce062728bfd71f8702d78"
CONCENTRATION_FIELD = "mean_distinct_kv_top_two_energy_share_by_block"
POSITIVE_FIELD = "positive_family_energy_count_by_block"
ZERO_FIELD = "zero_family_energy_count_by_block"
ROLES = (*FITS, "untouched")


def matches(document, expected):
    return all(type(document.get(key)) is type(value) and document.get(key) == value for key, value in expected.items())


def require_owner_directory(path):
    info = path.lstat()
    require(stat.S_ISDIR(info.st_mode) and stat.S_IMODE(info.st_mode) == 0o700 and info.st_uid == os.geteuid(),
            "an owner directory must be a real mode-0700 directory owned by the grader")


def read_pinned(path, pin, *, private=False):
    require(type(pin) is str and HEX.fullmatch(pin) is not None, "a complete independent SHA-256 is required")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as handle:
        info = os.fstat(handle.fileno())
        require(stat.S_ISREG(info.st_mode) and (not private or
                (info.st_uid == os.geteuid() and stat.S_IMODE(info.st_mode) == 0o600)),
                "a family tape must be a regular owner-owned mode-0600 file")
        payload = handle.read()
    require(sha256(payload).hexdigest() == pin, "a sealed input failed its independent SHA-256")
    return payload


def strict_json(payload):
    def fields(pairs):
        result = dict(pairs)
        require(len(result) == len(pairs), "duplicate JSON keys are inadmissible")
        return result

    def nonfinite(_):
        raise ValueError("nonfinite JSON numbers are inadmissible")

    return json.loads(payload, object_pairs_hook=fields, parse_constant=nonfinite)


def model_pins(source):
    require(source["study"] == "kam-wikisql-cross-fit-ov-geometry-v1"
            and source["design"]["seed_order"] == list(SEEDS), "the checkpoint authority has a different study or fits")
    pins = source["provenance"]["seed_checkpoint_pins"]
    require(set(pins) == set(map(str, SEEDS)), "the checkpoint authority lost a fixed fit")
    result = {}
    for seed in SEEDS:
        row = pins[str(seed)]
        require(set(row) == {f"{role}_{part}" for role in FITS for part in ("file", "parameters")}
                and all(type(pin) is str and HEX.fullmatch(pin) is not None for pin in row.values())
                and len(set(row.values())) == len(row), "invalid parent/endpoint checkpoint fingerprints")
        result[seed] = {role: {"checkpoint_sha256": row[f"{role}_file"], "parameter_sha256": row[f"{role}_parameters"]}
                        for role in FITS}
    return result


def expected_identities(pins, seed, phase):
    untouched = {"untouched": {"checkpoint_sha256": None, "parameter_sha256": None}}
    if phase == "base":
        return untouched
    return pins[seed] | untouched if phase == "canary" else pins[seed]


def cohort_authority(head_geometry, checkpoint_pins):
    previous = strict_json(read_pinned(head_geometry / "head-geometry-pooled.safe.json", HEAD_SELECTION_PIN))
    selection = previous["selection"]
    require(previous["study"] == "kam-wikisql-development-head-mask-selection-v1"
            and previous["scope"] == "stock development geometry only"
            and selection["geometry_only"] is True and selection["fixed_fit_ids"] == list(SEEDS)
            and selection["blocks_one_based"] == list(LAYERS)
            and selection["all_own_and_ordered_transfer_matches_passed"] is False,
            "the registered stock head geometry or closed intervention authority changed")
    require(set(previous["fit_receipts"]) == set(map(str, SEEDS)), "the head geometry authority lost a fixed fit")
    old = {}
    for i, seed in enumerate(SEEDS):
        commitment = previous["fit_receipts"][str(seed)]
        row = strict_json(read_pinned(head_geometry / f"head-geometry-{seed}.safe.json", commitment["sha256"]))
        expected = {"study": "kam-wikisql-development-block9-12-head-geometry-v1", "phase": "stock_only",
                    "seed": seed, "array_index": i, "paired_components": FAMILIES, "layers": list(LAYERS),
                    "job_id": commitment["job_id"], "adapter_sha256": commitment["adapter_sha256"],
                    "source_checkpoint_sha256": checkpoint_pins[seed]["parent"]["checkpoint_sha256"],
                    "stock_profiles_exported": True, "stock_logits_exact": True, "stock_margins_exact": True,
                    "archived_stock_margins_exact": True, "stock_output_unchanged": True,
                    "held_worlds_accessed": False, "outcomes_exported": False,
                    **{name: previous[name] for name in ("geometry_manifest_sha256", "development_receipt_sha256",
                                                        "held_half_receipt_sha256", "protocol_sha256")}}
        require(matches(row, expected) and row["adapter_sha256"] == checkpoint_pins[seed]["endpoint"]["checkpoint_sha256"]
                and set(row["profiles"]) == set(ARCHIVE_FIELDS), "a stock fit differs from its original source or checkpoint")
        old[seed] = row
    source = {name: previous[name] for name in ("geometry_manifest_sha256", "development_receipt_sha256", "held_half_receipt_sha256")}
    source |= {"wire_sha256": old[SEEDS[0]]["wire_sha256"], "head_selection_sha256": HEAD_SELECTION_PIN,
               "origin_protocol_sha256": PROTOCOL_PIN, "tokenizer_sha256": TOKENIZER_PIN}
    require(all(row["wire_sha256"] == source["wire_sha256"] for row in old.values()), "historical stock fits disagree on source wire")
    return previous, old, source


def check_receipt(safe, phase, seed, job, pins, source, old, canary_sha=None):
    require(type(job) is str and JOB.fullmatch(job) is not None, "an independent Slurm job ID is required")
    fitted, canary = phase == "fit", phase == "canary"
    identity = {
        **source, "study": WORKER_STUDY, "phase": phase, "seed": seed,
        "array_index": SEEDS.index(seed) if fitted else None, "job_id": job,
        "paired_components": 2 if canary else FAMILIES, "layers": list(LAYERS),
        "query_heads": HEADS, "kv_heads": KV_HEADS, "head_dimension": 128, "worlds_per_case": 3,
        "mirrors_per_world": 2, "checkpoint_identities": expected_identities(pins, seed, phase),
    }
    for name in ("roster_sha256", "model_manifest_sha256"):
        pin = safe[name]
        require(type(pin) is str and HEX.fullmatch(pin) is not None and (name not in source or pin == source[name]),
                "the frozen roster or model manifest differs from the common canary")
        identity[name] = pin
    report = {"stock_logits_exact": True, "stock_margins_exact": True,
              "archive_endpoint_margins_exact": fitted or canary, "archive_endpoint_aggregate_exact": fitted,
              "archived_aggregate_fields": list(ARCHIVE_FIELDS) if fitted else [],
              "held_worlds_accessed": False, "outcomes_exported": False}
    if fitted or canary:
        report["endpoint_geometry_sha256"] = old[str(seed)]["sha256"]
    if canary:
        widths = safe["canary_widths"]
        require(type(widths) is list and len(widths) == 2 and all(type(width) is int for width in widths)
                and 0 < widths[0] < widths[1], "the native canary did not cover both registered widths")
        extra = {"canary_widths"}
    else:
        report["canary_receipt_sha256"] = canary_sha
        extra = {"profiles_summary", "family_tape_sha256"}
        require(type(safe["profiles_summary"]) is dict and set(safe["profiles_summary"]) == set(identity["checkpoint_identities"])
                and type(safe["family_tape_sha256"]) is str and HEX.fullmatch(safe["family_tape_sha256"]) is not None,
                "the sealed family tape or role summaries are missing")
    require(set(safe) == set(identity) | set(report) | extra and matches(safe, identity | report),
            "a worker report differs from its sealed phase, paired checkpoint, stock parity or scheduler authority")
    return identity


def block_head_values(raw, field):
    require(type(raw) is list and len(raw) == len(LAYERS)
            and all(type(layer) is list and len(layer) == HEADS
                    and all(type(value) in (int, float) for value in layer) for layer in raw),
            "a blinded profile lost its block and query-head shape")
    values = np.asarray(raw, dtype=np.float64)
    require(np.isfinite(values).all() and np.all(values >= 0) and (field != "source_mass" or np.all(values <= 1)),
            "a blinded profile contains invalid source mass or projected energy")
    return values


def independent_family_mean(matrix):
    # Original GPU accumulation adds the positive family means in order and
    # divides once. A 64-epsilon relative window covers its <48 additions.
    return np.array([fsum(column) / FAMILIES for column in matrix.reshape(FAMILIES, -1).T]).reshape(len(LAYERS), HEADS)


def verify_family_means(data, safe, historical=None):
    require(set(safe) == {f"aggregate_{field}" for field in FIELDS} | {CONCENTRATION_FIELD, POSITIVE_FIELD, ZERO_FIELD},
            "the stock role summary schema changed")
    for field, matrix in zip(FIELDS, data, strict=True):
        reference = block_head_values(safe[f"aggregate_{field}"], field)
        require(np.allclose(independent_family_mean(matrix), reference, rtol=ROUNDING_RTOL, atol=0),
                "the sealed family profiles do not reconstruct the safe field within original rounding")
        if historical is not None:
            archived = block_head_values(historical[field], field)
            require(np.array_equal(reference.view(np.uint64), archived.view(np.uint64)),
                    "the endpoint aggregate does not exactly replay the previously published stock words")
    shares, totals = concentration(data[0])
    positive = (totals > 0).sum(axis=0).tolist()
    empty = [FAMILIES - n for n in positive]
    reported = safe[CONCENTRATION_FIELD]
    require(type(reported) is list and len(reported) == len(LAYERS) and all(type(v) in (int, float) for v in reported)
            and np.allclose(shares.mean(axis=0), reported, rtol=ROUNDING_RTOL, atol=0)
            and safe[POSITIVE_FIELD] == positive and safe[ZERO_FIELD] == empty,
            "stock concentration summary changed the zero-energy convention or counts")


def read_panel(payload, identity, summaries, historical=None):
    tape = strict_json(payload)
    require(set(tape) == set(identity) | {"records"} and matches(tape, identity)
            and type(tape["records"]) is dict and set(tape["records"]) == set(summaries),
            "the private tape metadata differs from its signed worker receipt")
    roster, data = None, {}
    for role, records in tape["records"].items():
        require(type(records) is list and len(records) == FAMILIES and all(type(row) is dict
                and set(row) == {"id", *FIELDS} and type(row["id"]) is str and bool(row["id"]) for row in records),
                "the private role tape must have 48 complete anonymous family profiles")
        ids = tuple(row["id"] for row in records)
        require(len(set(ids)) == FAMILIES and (roster is None or roster == ids),
                "anonymous family order differs between roles of the same worker")
        roster = ids
        matrices = tuple(np.stack([block_head_values(row[field], field) for row in records]) for field in FIELDS)
        verify_family_means(matrices, summaries[role], historical if role == "endpoint" else None)
        data[role] = matrices
    return roster, data


def reduce(args):
    read_pinned(args.protocol, PROTOCOL_PIN)
    pins = model_pins(strict_json(read_pinned(args.checkpoint_authority, CHECKPOINT_AUTHORITY_PIN)))
    previous, old, source = cohort_authority(args.head_geometry, pins)
    old_commitments = previous["fit_receipts"]
    canary_path, canary_sha, canary_job = args.canary
    canary = strict_json(read_pinned(Path(canary_path), canary_sha))
    canary_identity = check_receipt(canary, "canary", SEEDS[0], canary_job, pins, source, old_commitments)
    source |= {key: canary_identity[key] for key in ("roster_sha256", "model_manifest_sha256")}

    submitted = {}
    for seed_text, *receipt in args.fit:
        seed = int(seed_text)
        require(seed in SEEDS and seed not in submitted, "exactly the three distinct registered fits are required")
        submitted[seed] = receipt
    require(set(submitted) == set(SEEDS), "exactly the three distinct registered fits are required")
    receipts, jobs, digests = {}, {canary_job}, {canary_sha}
    for seed, (directory, pin, job) in [(None, args.untouched), *sorted(submitted.items())]:
        require(job not in jobs and pin not in digests, "all full workers and the canary must have distinct sealed jobs")
        folder = Path(directory)
        require_owner_directory(folder)
        safe = strict_json(read_pinned(folder / "receipt.safe.json", pin))
        phase = "base" if seed is None else "fit"
        identity = check_receipt(safe, phase, seed, job, pins, source, old_commitments, canary_sha=canary_sha)
        receipts[seed] = (folder, pin, safe, identity)
        jobs.add(job)
        digests.add(pin)

    # Check every safe worker/lineage first and every private checksum before
    # parsing any per-family profiles. There is no owner orientation input.
    tapes = {seed: read_pinned(folder / "families.private.json", safe["family_tape_sha256"], private=True)
             for seed, (folder, _, safe, _) in receipts.items()}
    require(len(set(safe["family_tape_sha256"] for _, _, safe, _ in receipts.values())) == len(receipts),
            "distinct stock roles cannot share a private tape commitment")
    panels, aggregates, roster = {}, {}, None
    for seed, (_, _, safe, identity) in receipts.items():
        summaries = safe["profiles_summary"]
        ids, panels[seed] = read_panel(tapes.pop(seed), identity, summaries, old[seed]["profiles"] if seed in old else None)
        require(roster is None or roster == ids, "anonymous family order differs between fit or base workers")
        roster = ids
        aggregates[seed] = {role: tuple(block_head_values(summary[f"aggregate_{field}"], field) for field in FIELDS)
                            for role, summary in summaries.items()}
    untouched = panels.pop(None)["untouched"]
    require(set(panels) == set(SEEDS), "the computational panel lost its three fixed fits")
    aggregates["untouched"] = aggregates.pop(None)["untouched"]
    result = analyze(panels, untouched, aggregates)
    return {
        "study": STUDY, "scope": "stock geometry on the original WikiSQL development families",
        "families": FAMILIES, "fixed_fits": list(SEEDS), "blocks_one_based": list(LAYERS),
        "untouched_full_panel_evaluations": 1, "worlds_per_family": 3, "orders_per_world": 2,
        "held_worlds_accessed": False, "answer_interventions_run": False,
        "all_native_stock_logit_and_margin_checks_passed": True,
        "all_endpoint_aggregate_fields_reproduced_by_worker": list(ARCHIVE_FIELDS),
        "owned_energy_and_mass_reconstruction_rounding_rtol": ROUNDING_RTOL,
        "anonymous_family_order_exact_across_roles_and_fits": True,
        "owner_reducer_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "protocol_sha256": PROTOCOL_PIN, "checkpoint_authority_sha256": CHECKPOINT_AUTHORITY_PIN,
        "archived_head_selection_sha256": HEAD_SELECTION_PIN,
        "canary": {"job_id": canary_job, "sha256": canary_sha}, "source": source,
        "workers": {"untouched" if seed is None else str(seed): {"receipt_sha256": pin,
                     "family_tape_sha256": safe["family_tape_sha256"], "job_id": safe["job_id"],
                     "checkpoint_identities": safe["checkpoint_identities"]}
                    for seed, (_, pin, safe, _) in receipts.items()},
        "bootstrap": {"whole_family_draws": DRAWS, "rng": "NumPy PCG64", "seed": BOOTSTRAP_SEED,
                      "interval": "two-sided 95% paired percentile", "fits_and_blocks_fixed_within_family": True},
        "thresholds": {"minimum_energy_share_gain": MIN_EFFECT, "requires_positive_lower_95_bound": True,
                       "requires_positive_mean_in_every_fixed_fit": True, "zero_total_energy_share": 0},
        **result,
    }


def write(args):
    require_owner_directory(args.out.parent)
    inputs = [args.head_geometry, Path(args.untouched[0]), *(Path(entry[1]) for entry in args.fit)]
    require(not args.out.exists() and not args.out.is_symlink()
            and all(not args.out.parent.resolve().is_relative_to(path.resolve()) for path in inputs),
            "aggregate output must be fresh and outside the sealed worker directories")
    result = reduce(args)
    with NamedTemporaryFile(prefix=".pending-head-origin-", dir=args.out.parent) as draft:
        draft.write(json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() + b"\n")
        draft.flush()
        os.link(draft.name, args.out)


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for name in ("protocol", "head-geometry", "checkpoint-authority", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--canary", nargs=3, required=True, metavar=("SAFE", "SHA", "JOB"))
    parser.add_argument("--untouched", nargs=3, required=True, metavar=("DIRECTORY", "SAFE_SHA", "JOB"))
    parser.add_argument("--fit", nargs=4, action="append", required=True, metavar=("SEED", "DIRECTORY", "SAFE_SHA", "JOB"))
    write(parser.parse_args())


if __name__ == "__main__":
    main()
