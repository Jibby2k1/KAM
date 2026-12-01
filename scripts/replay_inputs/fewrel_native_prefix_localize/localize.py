#!/usr/bin/env python3
"""Separate numerics of the shared prefill from one-shot cache storage."""

from argparse import ArgumentParser
import importlib.util
import json
import os
from pathlib import Path

import numpy as np


BASE = Path(__file__).resolve().parent
PARENT = BASE.parent / "native_prefix_crossover"
spec = importlib.util.spec_from_file_location("frozen_prefix_overlap", PARENT / "crossover.py")
ancestor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ancestor)
read, dump, require, digest = ancestor.read, ancestor.dump, ancestor.require, ancestor.digest


def verified():
    planpath = BASE / "protocol.json"
    plan = read(planpath)
    lockpath = BASE / "execution-lock.json"
    for name, expected in read(lockpath)["files"].items():
        require(digest(BASE / name) == expected, "localization source changed")
    require(read(BASE / "design-lock.json")["protocol_sha256"] == digest(planpath), "localization protocol changed")
    for name, expected in plan["ancestor_files"].items():
        require(digest(PARENT / name) == expected, "locked crossover dependency changed")
    previous, reader_plan, _ = ancestor.verified()
    return plan, previous, reader_plan, digest(lockpath)


def stock_repeated(sweep, inputs):
    reader = sweep.reader
    n = len(inputs)
    p = sweep.ancestor.common_prefix(inputs)
    live = reader.make_cache(reader.model)
    require(all(type(c) is reader.kv_type for c in live), "stock prefill cache type changed")
    reader.model.model(reader.matrix([inputs[0][:p]]), cache=live)
    branches = []
    for cell in live:
        k, v, offset = cell.state
        require(offset == p, "stock branch position drift")
        stock = reader.kv_type()
        stock.state = (sweep.mx.repeat(k[..., :p, :], n, axis=0),
                       sweep.mx.repeat(v[..., :p, :], n, axis=0), offset)
        branches.append(stock)
    return reader.read([row[p:] for row in inputs], cache=branches)


def compare(a, b):
    original = ancestor.check(a, b)
    aa, bb = a.astype(np.float64), b.astype(np.float64)
    margins = [values[:,0]-values[:,1] for values in (aa,bb)]
    decisions = [np.sign(values[:,0]-values[:,1]) for values in (a,b)]
    nonzero = (decisions[0] != 0) & (decisions[1] != 0)
    return original | {
        "maximum_absolute_AB_logit_difference":float(np.max(np.abs(aa-bb))),
        "maximum_absolute_AB_margin_difference":float(np.max(np.abs(margins[0]-margins[1]))),
        "minimum_absolute_reference_margin":float(np.min(np.abs(margins[0]))),
        "reference_ties":int(np.count_nonzero(decisions[0]==0)),
        "proposal_ties":int(np.count_nonzero(decisions[1]==0)),
        "tie_status_changes":int(np.count_nonzero((decisions[0]==0)!=(decisions[1]==0))),
        "non_tied_choice_changes":int(np.count_nonzero(nonzero&(decisions[0]!=decisions[1]))),
    }


def run(model, out, plan, inherited, reader_plan, lock):
    reader = ancestor.SweepReader(model, reader_plan)
    raw = ancestor.raw_fixture(reader)
    current = ancestor.model_inputs(reader, inherited)
    earlier = read(PARENT / "aggregate.json")
    require(earlier["timed_cells"] == 0 and earlier["raw_cache_boundary"] == raw, "generated cache evidence did not reproduce")
    outputs = []
    all_comparisons = []
    reproduced = []
    for (cell, job), expected in zip(current, earlier["verification_only"], strict=True):
        require(cell == {name: expected[name] for name in cell}, "same generated cell did not reproduce")
        arms = {
            "full": lambda: reader.score(job, ancestor.FULL),
            "stock_repeated": lambda: stock_repeated(reader, job),
            "one_shot": lambda: reader.score(job, ancestor.SHARED),
        }
        if cell["batch"] == 4:
            arms["ancestral_repeated_batch_four"] = lambda: reader.reader.score(job, ancestor.source.ORIGINAL)
            arms["ancestral_one_shot_batch_four"] = lambda: reader.reader.score(job, ancestor.source.LOW)
        passes = [{arm: go() for arm, go in arms.items()} for _ in range(plan["measure"]["repetitions"])]
        paired = []
        for result in passes:
            full, repeated, one_shot = (result[name] for name in ("full", "stock_repeated", "one_shot"))
            checks = {
                "padded_full_to_stock_repeated": compare(full, repeated),
                "stock_repeated_to_one_shot": compare(repeated, one_shot),
                "padded_full_to_one_shot": compare(full, one_shot),
            }
            reproduced.append(ancestor.check(full, one_shot) == expected["warm"])
            if cell["batch"] == 4:
                checks["ancestral_repeated_to_general_stock"] = compare(result["ancestral_repeated_batch_four"], repeated)
                checks["ancestral_one_shot_to_general_one_shot"] = compare(result["ancestral_one_shot_batch_four"], one_shot)
            paired.append(checks)
        repeats = {arm:compare(passes[0][arm], passes[1][arm]) for arm in arms}
        all_comparisons.extend(repeats.values())
        all_comparisons.extend(check for repetition in paired for check in repetition.values())
        outputs.append(cell | {"route_comparisons":paired, "same_route_repetition":repeats})
    decision_gate = not any(x["choice_or_tie_changes"] for x in all_comparisons)
    reproduced_gate = all(reproduced)
    counts = {"all_three_bit_equal":0, "only_full_to_stock_mismatch":0, "stock_to_one_shot_mismatch":0}
    for row in outputs:
        c = row["route_comparisons"][0]
        full = c["padded_full_to_stock_repeated"]
        stock = c["stock_repeated_to_one_shot"]
        if stock["AB_bits_equal"] != stock["AB_elements"]:
            counts["stock_to_one_shot_mismatch"] += 1
        elif full["AB_bits_equal"] != full["AB_elements"]:
            counts["only_full_to_stock_mismatch"] += 1
        else:
            counts["all_three_bit_equal"] += 1
    report = {
        "execution_lock_sha256":lock,"runtime":reader.reader.runtime,"no_timing_or_memory_calls":True,
        "older_admission_bit_counts_reproduced":reproduced_gate,"logical_cache_bits_reproduced":True,
        "natural_inputs_read":0,"cells":outputs,"route_attribution_counts":counts,
        "all_choices_and_ties_exact":decision_gate,
        "eligible_for_separate_choice_only_timing_protocol":decision_gate and reproduced_gate,
    }
    dump(out,report)
    print(json.dumps({name:report[name] for name in (
        "route_attribution_counts","older_admission_bit_counts_reproduced","all_choices_and_ties_exact",
    )},sort_keys=True))


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--static-check", action="store_true")
    args = parser.parse_args()
    plan, inherited, reader_plan, lock = verified()
    if args.static_check:
        a = np.array([[1,1],[2,1],[1,3]],dtype=np.float32)
        b = np.array([[1,0],[1,2],[1,3]],dtype=np.float32)
        counts = compare(a,b)
        require(counts["reference_ties"]==1 and counts["proposal_ties"]==0 and counts["tie_status_changes"]==1
                and counts["non_tied_choice_changes"]==1 and counts["choice_or_tie_changes"]==2
                and counts["maximum_absolute_AB_logit_difference"]==1
                and counts["maximum_absolute_AB_margin_difference"]==2, "numerical delta fixture failed")
        print("Numerical diagnostic and immutable generated source closure passed CPU fixture.")
        return
    require(args.model and args.output, "supply the pinned local model and a fresh receipt")
    run(args.model,args.output,plan,inherited,reader_plan,lock)


if __name__=="__main__":
    main()
