"""Count unexposed same-stream windows using only the original public position metadata."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import fit_probe_layout as original
import verify_live_token_restart as commissioning


STUDY = "kam-live-token-continuation-position-only-feasibility-v1"
LAYOUT_HELPER = "2e63e022576cdac2f1cff38f91f203c4f2b051784bc4769ed555fdef859f6131"
GRID_WIDTH = 513
BEFORE_STEPS = 256
SUFFIX_STEPS = 256
DOMAINS, MIXTURE = ("wiki", "code", "math"), (4, 2, 2)
SEEDS, ARMS = commissioning.SEEDS, commissioning.ARMS
require = commissioning.require


def verify_metadata(manifest, training):
    require(commissioning.exact_keys(manifest, (f"{domain}-{role}" for domain in DOMAINS for role in ("train", "validation", "test"))),
            "the exact original tokenization manifest split inventory differs")
    lengths = []
    for domain in DOMAINS:
        row = manifest[f"{domain}-train"]
        require(commissioning.exact_keys(row, ("tokens", "source_sha256", "sha256"))
                and type(row["tokens"]) is int and GRID_WIDTH <= row["tokens"] <= 2_000_000
                and all(commissioning.pin(row[key]) for key in ("source_sha256", "sha256")),
                "a manifest train domain lacks its committed source, token count or token-array hash")
        lengths.append(row["tokens"])
    expected = {"protocol": "kam-live-token-factorial-v1", "context": GRID_WIDTH - 1, "microbatch": list(MIXTURE),
                "steps": BEFORE_STEPS, "checkpoints": list(commissioning.AGES), "seeds": list(SEEDS),
                "token_manifest_sha256": commissioning.CORPUS}
    require(type(training) is dict and all(key in training and commissioning.equal_tree(training[key], value)
                                           for key, value in expected.items()),
            "the original fit plan no longer describes these lengths, seed roster and 4/2/2 mixture")
    return lengths


def reconstruct(lengths, authority):
    require((original.DOMAINS, original.BATCHES, original.WIDTH, original.AGES, original.SEEDS, original.ARMS) ==
            (DOMAINS, MIXTURE, GRID_WIDTH - 1, commissioning.AGES, SEEDS, ARMS),
            "the pinned layout helper and fixed original training geometry disagree")
    # The original function only uses len(stream). These symbolic ranges contain no corpus words.
    lengths_only = tuple(range(length) for length in lengths)
    by_seed, seals = {}, {}
    for seed in SEEDS:
        plan = original.layout(lengths_only, seed)
        require(len(plan) == len(DOMAINS) and all(matrix.shape == (BEFORE_STEPS, count)
                                                 for matrix, count in zip(plan, MIXTURE, strict=True)),
                "the original RNG recreation returned a different exposure layout")
        digest = original.schedule_digest(plan)
        require(all(digest == authority[str(seed)][arm]["exposure_sha256"] for arm in ARMS),
                "recreated domain draws differ from the public archived fit exposure")
        by_seed[seed] = plan
        seals[str(seed)] = digest
    return by_seed, seals


def covered_union(starts, length, width):
    """Union of consumed half-open intervals, merging touching intervals as one span."""
    require(type(length) is int and type(width) is int and length >= width >= 1, "invalid stream/window extent")
    merged = []
    for left in sorted(starts):
        require(type(left) is int and 0 <= left <= length - width, "a saved exposure lies outside its token stream")
        right = left + width
        if merged and left <= merged[-1][1]:
            merged[-1] = merged[-1][0], max(merged[-1][1], right)
        else:
            merged.append((left, right))
    return merged


def free_gaps(blocks, length):
    previous = 0
    for lo, hi in blocks:
        if previous < lo:
            yield previous, lo
        previous = hi
    if previous < length:
        yield previous, length


def grid_cells_in_gap(lo, hi, width):
    # Eligible start indices t satisfy lo <= width*t <= hi - width.
    return max(0, (hi - width) // width - (lo + width - 1) // width + 1)


def summarize_domain(length, starts, width=GRID_WIDTH):
    merged = covered_union(starts, length, width)
    gaps = tuple(free_gaps(merged, length))
    occupied = sum(hi - lo for lo, hi in merged)
    grid = sum(grid_cells_in_gap(lo, hi, width) for lo, hi in gaps)
    optimal = sum((hi - lo) // width for lo, hi in gaps)
    require(occupied + sum(hi - lo for lo, hi in gaps) == length and 0 <= grid <= optimal <= length // width,
            "exposure occupancy or disjoint-window capacity does not close")
    return {
        "manifest_train_tokens": length, "historical_windows_in_three_seed_plans": len(starts),
        "tokens_in_historical_union": occupied, "unexposed_token_positions": length - occupied,
        "origin_zero_total_grid_windows": length // width,
        "unexposed_origin_zero_disjoint_grid_windows": grid,
        "arbitrary_origin_maximum_disjoint_windows_position_only": optimal,
    }


def capacity(body, *, steps=SUFFIX_STEPS):
    need = {domain: steps * count for domain, count in zip(DOMAINS, MIXTURE, strict=True)}
    keys = ("unexposed_origin_zero_disjoint_grid_windows", "arbitrary_origin_maximum_disjoint_windows_position_only")
    return {
        name: {
            "max_4_2_2_steps_from_one_shared_pool": min(body[domain][key] // count for domain, count in zip(DOMAINS, MIXTURE, strict=True)),
            "max_4_2_2_steps_per_seed_if_all_three_have_disjoint_suffixes": min(
                body[domain][key] // (len(SEEDS) * count) for domain, count in zip(DOMAINS, MIXTURE, strict=True)),
            "meets_256_steps_with_shared_across_seed_pool": all(body[domain][key] >= need[domain] for domain in DOMAINS),
            "meets_256_steps_with_mutually_disjoint_three_seed_pools": all(
                body[domain][key] >= len(SEEDS) * need[domain] for domain in DOMAINS),
        }
        for name, key in zip(("origin_zero_grid", "arbitrary_origin_position_only"), keys, strict=True)
    }


def load_json(path, stamp):
    # Data and checkpoint paths are deliberately absent.
    return json.loads(commissioning.read_bytes(path, stamp)[0])


def run(args):
    commissioning.read_bytes(Path(original.__file__), LAYOUT_HELPER)
    manifest = load_json(args.token_manifest, commissioning.CORPUS)
    training = load_json(args.training_spec, commissioning.TRAINING)
    authority = commissioning.docket(load_json(args.fit_authority, commissioning.AUTHORITY))
    lengths = verify_metadata(manifest, training)
    plans, exposure = reconstruct(lengths, authority)
    results = {}
    for j, domain in enumerate(DOMAINS):
        all_historical = [int(item) for seed in SEEDS for item in plans[seed][j].flatten()]
        results[domain] = summarize_domain(lengths[j], all_historical)
    need = dict(zip(DOMAINS, (SUFFIX_STEPS * n for n in MIXTURE), strict=True))
    return {
        "study": STUDY, "token_manifest_sha256": commissioning.CORPUS, "training_spec_sha256": commissioning.TRAINING,
        "fit_authority_sha256": commissioning.AUTHORITY, "layout_helper_sha256": LAYOUT_HELPER,
        "historical_steps_per_seed": BEFORE_STEPS, "historical_seed_layouts": len(SEEDS), "matched_arms_per_seed": len(ARMS),
        "all_public_exposure_hashes_reproduced": True, "regenerated_original_public_exposure_sha256_by_seed": exposure,
        "window_tokens_including_answer_tail": GRID_WIDTH, "grid_origin": 0, "requested_steps": SUFFIX_STEPS,
        "windows_per_step_by_domain": dict(zip(DOMAINS, MIXTURE, strict=True)), "required_windows_per_seed_by_domain": need,
        "domain_counts": results, "capacity": capacity(results),
        "scope": "same_stream_position_only_from_public_metadata",
        "token_arrays_opened_or_hashed": False, "token_values_read": False, "continuation_windows_selected": False,
        "document_boundary_or_content_duplicate_checks_run": False, "witness_or_held_overlap_checks_run": False,
        "training_run": False,
    }


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for name in ("token-manifest", "training-spec", "fit-authority", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    try:
        raw = commissioning.canon(run(args))
        with NamedTemporaryFile(prefix=".unused-positions-", dir=args.out.parent) as temporary:
            temporary.write(raw)
            temporary.flush()
            os.fsync(temporary.fileno())
            os.link(temporary.name, args.out)
        print(sha256(raw).hexdigest(), args.out.name)
    except ValueError as error:
        parser.exit(1, f"Positional continuation feasibility stopped: {error}\n")
    except Exception as error:
        parser.exit(1, f"Positional continuation feasibility stopped ({type(error).__name__}).\n")


if __name__ == "__main__":
    main()
