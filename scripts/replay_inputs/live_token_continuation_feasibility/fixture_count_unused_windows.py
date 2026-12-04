"""Generated safeguards for half-open endpoints, seed schedule authority and manifest shape."""

from copy import deepcopy
from functools import lru_cache
from itertools import combinations

import count_unused_windows as census


def fails(fn, message):
    try:
        fn()
    except ValueError as error:
        assert message in str(error), str(error)
    else:
        raise AssertionError(f"expected refusal for {message}")


def brute_counts(length, width, starts):
    possible = [candidate for candidate in range(length - width + 1) if all(
        candidate + width <= prior or prior + width <= candidate for prior in starts)]
    grid = sum(value % width == 0 for value in possible)

    @lru_cache
    def opt(start):
        return max((1 + opt(value + width) for value in possible if value >= start), default=0)

    return grid, opt(0)


def geometry():
    # The first grid window ends at the earlier occupied start, and the third starts at its end.
    assert census.summarize_domain(9, [3], width=3)["unexposed_origin_zero_disjoint_grid_windows"] == 2
    assert census.summarize_domain(9, [2], width=3)["unexposed_origin_zero_disjoint_grid_windows"] == 1
    assert census.covered_union([3, 3, 4, 7], 10, 3) == [(3, 10)]
    assert census.summarize_domain(10, [], width=3)["unexposed_origin_zero_disjoint_grid_windows"] == 3
    fails(lambda: census.summarize_domain(7, [5], width=3), "outside")
    for size in range(4, 12):
        for width in range(2, 5):
            if width > size:
                continue
            for used_count in range(4):
                for used in combinations(range(size - width + 1), used_count):
                    report = census.summarize_domain(size, used, width)
                    grid, max_pack = brute_counts(size, width, used)
                    assert report["unexposed_origin_zero_disjoint_grid_windows"] == grid
                    assert report["arbitrary_origin_maximum_disjoint_windows_position_only"] == max_pack


def provenance():
    sizes = (5403, 2613, 8127)
    authority = {}
    for seed in census.SEEDS:
        schedule = census.original.layout(tuple(range(size) for size in sizes), seed)
        pin = census.original.schedule_digest(schedule)
        authority[str(seed)] = {arm: {"exposure_sha256": pin} for arm in census.ARMS}
    plans, pins = census.reconstruct(sizes, authority)
    assert set(plans) == set(census.SEEDS) and len(set(pins.values())) == 3
    changed = deepcopy(authority)
    changed[str(census.SEEDS[0])][census.ARMS[-1]]["exposure_sha256"] = "b" * 64
    fails(lambda: census.reconstruct(sizes, changed), "public archived fit exposure")
    fails(lambda: census.reconstruct(sizes[::-1], authority), "public archived fit exposure")

    training = {"protocol": "kam-live-token-factorial-v1", "context": 512, "microbatch": [4, 2, 2], "steps": 256,
                "checkpoints": [64, 128, 192, 256], "seeds": list(census.SEEDS),
                "token_manifest_sha256": census.commissioning.CORPUS}
    manifest = {f"{domain}-{role}": {"tokens": length, "source_sha256": "c" * 64, "sha256": "a" * 64}
                for length, domain in zip(sizes, census.DOMAINS, strict=True) for role in ("train", "validation", "test")}
    assert census.verify_metadata(manifest, training) == list(sizes)
    broken = dict(training, microbatch=[2, 4, 2])
    fails(lambda: census.verify_metadata(manifest, broken), "4/2/2 mixture")
    manifest["wiki-train"]["tokens"] = 512
    fails(lambda: census.verify_metadata(manifest, training), "manifest train domain")


def pooling():
    grid = (1010, 2100, 2100)
    loose = (1300, 2200, 2200)
    cells = {domain: {"unexposed_origin_zero_disjoint_grid_windows": a,
                      "arbitrary_origin_maximum_disjoint_windows_position_only": b}
             for domain, a, b in zip(census.DOMAINS, grid, loose, strict=True)}
    result = census.capacity(cells)
    assert not result["origin_zero_grid"]["meets_256_steps_with_shared_across_seed_pool"]
    assert result["arbitrary_origin_position_only"]["meets_256_steps_with_shared_across_seed_pool"]
    assert not result["arbitrary_origin_position_only"]["meets_256_steps_with_mutually_disjoint_three_seed_pools"]


if __name__ == "__main__":
    geometry()
    provenance()
    pooling()
    print("Generated boundaries matched exhaustive packing, and seed/source/pool safeguards passed.")
