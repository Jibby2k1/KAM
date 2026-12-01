"""Stress exact historical payload retention with paired simulated arrival lags."""
from argparse import ArgumentParser
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np

from prepare_kam_vintage_revisions import read_series
from replay import audit_source, choose_histories


ROOT = Path(__file__).resolve().parent
LAGS = (0, 2, 8, 32)
SEEDS = tuple(range(8))


def sha(raw):
    return sha256(raw).hexdigest()


def starts(payloads):
    return tuple(i for i, payload in enumerate(payloads) if i == 0 or payload != payloads[i - 1])


def frontier(payloads, arrivals):
    """Maintain the exact previous-prefix lookup as a canonical arrival step function."""
    thresholds, values, selected = [], [], []
    for i, (payload, arrival) in enumerate(zip(payloads, arrivals, strict=True)):
        after = bisect_right(thresholds, arrival)
        current = values[after - 1] if after else 0
        if current == payload and after == len(thresholds):
            continue
        selected.append(i)
        before = bisect_left(thresholds, arrival)
        del thresholds[before:]
        del values[before:]
        if not values or values[-1] != payload:
            thresholds.append(arrival)
            values.append(payload)
    return tuple(selected)


def axes(arrivals):
    if not arrivals:
        return (0,)
    return (min(arrivals) - 1, *sorted(set(arrivals)))


def complete_grid(payloads, arrivals, keep, knowledge):
    positions = {point: j for j, point in enumerate(knowledge)}
    current = [0] * len(knowledge)
    grid = [tuple(current)]
    active = set(keep)
    for i, (value, arrival) in enumerate(zip(payloads, arrivals, strict=True)):
        if i in active:
            start = positions[arrival]
            current[start:] = [value] * (len(knowledge) - start)
        grid.append(tuple(current))
    return tuple(grid)


def fixture():
    number_histories = number_subsets = 0
    for width in range(5):
        for payloads in product((1, 2), repeat=width):
            for offsets in product((0, 1, 2), repeat=width):
                arrivals = tuple(i + offset for i, offset in enumerate(offsets))
                knowledge = axes(arrivals)
                original = complete_grid(payloads, arrivals, range(width), knowledge)
                selected = set(frontier(payloads, arrivals))
                for s in range(width + 1):
                    for retained in combinations(range(width), s):
                        assert (complete_grid(payloads, arrivals, retained, knowledge) == original) == selected.issubset(retained)
                        number_subsets += 1
                if list(arrivals) == sorted(arrivals):
                    assert tuple(sorted(selected)) == starts(payloads)
                number_histories += 1
    assert starts((1, 1)) == (0,) and frontier((1, 1), (2, 1)) == (0, 1)
    return {"generated_histories": number_histories, "checked_subsets": number_subsets,
            "same_value_rows_needed_with_reversed_arrival": 2}


def vector_case(values, arrivals):
    knowledge = axes(arrivals)
    truth = complete_grid(values, arrivals, range(len(values)), knowledge)
    exact = frontier(values, arrivals)
    independent = tuple(i for i in range(len(values)) if truth[i] != truth[i + 1])
    assert exact == independent
    assert complete_grid(values, arrivals, exact, knowledge) == truth
    one_clock = starts(values)
    assert set(one_clock).issubset(exact)
    baseline = complete_grid(values, arrivals, one_clock, knowledge)
    flat = [(want, got) for x, y in zip(truth, baseline, strict=True) for want, got in zip(x, y, strict=True)]
    known = [(want, got) for want, got in flat if want]
    return (len(one_clock), len(exact), len(flat), sum(w == g for w, g in flat), len(known),
            sum(w == g for w, g in known), sum(g == 0 for _, g in known), int(len(exact) <= 8))


def fed_histories(src, fed_manifest):
    out = {}
    for line in fed_manifest.read_text().splitlines():
        expected, name = line.split()
        raw = src / name
        assert sha(raw.read_bytes()) == expected
        code = raw.stem.removeprefix("fed-")
        histories = read_series(raw, code)
        keys = [i for i, history in histories.items() if 1992 <= i // 4 <= 2010 and len(history) >= 40]
        chosen = sorted(keys, key=lambda k: sha(f"payload-frontier-v1:{code}:{k}".encode()))[:32]
        assert len(chosen) == 32
        for key in chosen:
            out[code, key] = tuple(sorted(histories[key].items()))[:40]
    return out


def euro_histories(src):
    _, countries, rows = audit_source(src)
    public_counts, subset = choose_histories(countries, rows)
    pref = defaultdict(list)
    for cc, month, release, value in rows:
        if 2020 <= month // 12 <= 2022:
            pref[cc, month].append((release, value))
    out = {}
    for cc in countries:
        months = [month for (key, month), versions in pref.items() if key == cc and len(versions) >= 40]
        assert len(months) == public_counts[cc]
        selected = sorted(months, key=lambda month: sha(f"eurostat-payload-v1:{cc}:{month}".encode()))[:32]
        histories = [tuple(sorted(pref[cc, month]))[:40] for month in selected]
        assert histories == subset[cc] and len(selected) == len(histories) == 32
        out.update({(cc, month): history for month, history in zip(selected, histories, strict=True)})
    return out


def delay_source(archive, history_key, values, delay, seed):
    index_seed = f"bitemporal-payload-E156:{archive}:{history_key[0]}:{history_key[1]}:{seed}:"
    cube = [int.from_bytes(sha256((index_seed + str(i)).encode()).digest()[:4]) for i in range(len(values))]
    return tuple(i + ((drive * (delay + 1)) >> 32) for i, drive in enumerate(cube))


def claims(totals, sampled_histories):
    original, retained, all_grid, all_match, known, match, failures, under = totals
    return {"one_clock_mean_rows": original / sampled_histories, "minimal_two_clock_mean_rows": retained / sampled_histories,
            "added_minimal_rows": (retained - original) / sampled_histories, "all_cutoffs": all_grid,
            "one_clock_all_cutoff_accuracy": all_match / all_grid, "supported_cutoffs": known,
            "one_clock_supported_accuracy": match / known, "one_clock_false_absence": failures / known,
            "eight_row_exact_fraction": under / sampled_histories, "two_clock_all_cutoff_accuracy": 1.0}


def audit_archive(archive, histories, locked_single_clock_rows):
    assert len(histories) == 192
    outputs = {}
    blocks = sorted({key[1] for key in histories})
    index = {key: position for position, key in enumerate(blocks)}
    rng = np.random.default_rng(905213)
    draws = rng.integers(0, len(blocks), size=(4096, len(blocks)))
    for lag in LAGS:
        grid = np.zeros((len(blocks), 8), dtype=np.int64)
        block_count = np.zeros(len(blocks), dtype=np.int64)
        for key, registry in histories.items():
            assert len(registry) == 40 and tuple(sorted(registry)) == registry
            canonical = tuple(item[1] for item in registry)
            codes = {value: i + 1 for i, value in enumerate(dict.fromkeys(canonical))}
            payloads = tuple(codes[value] for value in canonical)
            for seed in SEEDS:
                arrival = delay_source(archive, key, payloads, lag, seed)
                values = vector_case(payloads, arrival)
                grid[index[key[1]]] += values
                block_count[index[key[1]]] += 1
        if lag == 0:
            assert grid[:, 0].sum() == grid[:, 1].sum() == locked_single_clock_rows * len(SEEDS)
            assert grid[:, 2].sum() == grid[:, 3].sum() and grid[:, 4].sum() == grid[:, 5].sum()
        result = claims(grid.sum(0).tolist(), int(block_count.sum()))
        sample = grid[draws].sum(1)
        count = block_count[draws].sum(1)
        reps = {"added_minimal_rows": (sample[:, 1] - sample[:, 0]) / count,
                "one_clock_supported_loss": 1 - sample[:, 5] / sample[:, 4]}
        result["conditional_95pct"] = {key: np.quantile(estimate, (.025, .975)).tolist() for key, estimate in reps.items()}
        result["history_seed_units"] = int(block_count.sum())
        outputs[str(lag)] = result
    return {"histories": len(histories), "observed_calendar_blocks": len(blocks), "by_maximum_lag_in_issue_slots": outputs}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--fed", type=Path, required=True)
    parser.add_argument("--fed-manifest", type=Path, required=True)
    parser.add_argument("--eurostat", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    preflight = fixture()
    results = {
        "Philadelphia Fed": audit_archive("Fed", fed_histories(args.fed, args.fed_manifest), 598),
        "Eurostat": audit_archive("Eurostat", euro_histories(args.eurostat), 1020),
    }
    target = [source["by_maximum_lag_in_issue_slots"]["8"] for source in results.values()]
    success = all(row["added_minimal_rows"] >= 3 and 1 - row["one_clock_supported_accuracy"] >= .01 for row in target)
    receipt = {"protocol_sha256": sha((ROOT / "PROTOCOL.md").read_bytes()),
               "script_sha256": sha(Path(__file__).read_bytes()), "fixture": preflight,
               "archives": results, "lag8_magnitude_gate": success,
               "arrival_coordinates": "simulated", "paired_noise_replicates": len(SEEDS), "bootstrap_draws": 4096}
    with args.output.open("x") as output:
        json.dump(receipt, output, indent=2, sort_keys=True, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
