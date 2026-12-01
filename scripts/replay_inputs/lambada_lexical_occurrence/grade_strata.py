"""Read the externally sealed E164 scores and join the already-frozen E168 source cells."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from math import exp, fsum
from pathlib import Path
import sys

import numpy as np

from classify_source import P, ROOT, read, save, sha

G = ROOT / "grade-plan.json"


def checked(path, pin):
    assert sha(path) == pin, f"Commitment failed for {path.name}"
    return read(path)


def all_outputs(args, spec, grade):
    parent = args.parent
    frozen = spec["registered_parent"]
    protocol = checked(parent / "plan.json", frozen["scoring_plan_sha256"])
    source = checked(parent / "source-receipt.json", frozen["source_receipt_sha256"])
    assert sha(parent / "grade_local.py") == frozen["scorer_source_sha256"]
    assert sha(parent / "common.py") == grade["parent_common_source_sha256"]
    assert sha(parent / "checkpoints.json") == grade["parent_checkpoint_roster_sha256"]
    expected = grade["expected_E164_score_seal_sha256"]
    assert args.expected_score_seal == expected
    # Authenticate every file as bytes before any committed score JSON is parsed.
    seal = checked(args.run / "score-seal.json", expected)
    terminal = read(args.run / "terminal.json")
    assert terminal["score_seal_sha256"] == expected and terminal["status"] == "sealed-complete"
    tags = {"-".join(map(str, row)) for row in protocol["checkpoints"]}
    assert set(seal["raw_score_sha256"]) == tags
    for tag in sorted(tags):
        assert sha(args.run / f"private-{tag}.json") == seal["raw_score_sha256"][tag]
    sys.path.insert(0, str(parent))
    path = parent / "grade_local.py"
    loader = spec_from_file_location("e164_native_score_verifier", path)
    module = module_from_spec(loader)
    loader.loader.exec_module(module)
    values, shape, timing = module.authenticated(args.run, source, protocol, expected)
    return values, shape, source, timing


def join_map(args, spec, grade, audited_lengths):
    source = checked(args.blind / "source-counts.json", grade["blind_source_counts_sha256"])
    assert source["protocol_sha256"] == sha(P)
    assert source["model_result_files_read"] == source["hpg_calls"] == 0
    mapping = checked(args.blind / "private-strata.json", source["private_map_sha256"])
    assert len(mapping) == len(audited_lengths) == source["rows"] == spec["rows"]
    counts, groups = Counter(), {}
    categories = np.empty(len(mapping), dtype=np.int8)
    group_ids = np.empty(len(mapping), dtype=np.int64)
    category_order = spec["categories"]
    for i, (cell, (targets, context)) in enumerate(zip(mapping, audited_lengths, strict=True)):
        assert cell["i"] == i and cell["target_tokens"] == targets and cell["context_tokens"] == context
        name = cell["stratum"]
        categories[i] = category_order.index(name)
        group = cell["g"]
        assert type(group) is int
        groups.setdefault(name, set()).add(group)
        group_ids[i] = group
        counts[name] += 1
    assert sha256(categories.tobytes()).hexdigest() == grade["ordered_category_sha256"] == source["ordered_category_sha256"]
    assert all(counts[k] == source["strata"][k]["rows"] for k in category_order)
    assert all(len(groups[k]) == source["strata"][k]["exact_source_groups"] for k in category_order)
    assert len(set(group_ids.tolist())) == source["groups"]
    return source, categories, group_ids


def vectors(record):
    full, local = (record["by_mode"][m] for m in ("full", "local"))
    for side in (full, local):
        assert all(row["id"] == i for i,row in enumerate(side))
    fa, la = (np.asarray([x["greedy_word"] for x in side], dtype=np.float64) for side in (full,local))
    fn, ln = (np.asarray([x["word_nll"] for x in side], dtype=np.float64) for side in (full,local))
    return np.stack((fa, fn, fa-la, ln-fn), axis=-1)


def absolute(record, indices):
    out = {}
    for mode in ("full", "local"):
        rows = record["by_mode"][mode]
        exact = sum(rows[k]["greedy_word"] for k in indices)
        tokens = sum(rows[k]["target_tokens"] for k in indices)
        nll = fsum(rows[k]["word_nll"] for k in indices)
        n = len(indices)
        out[mode] = {"word_accuracy": exact / n, "word_nll": nll / n, "word_perplexity": exp(nll / n),
                     "greedy_word_exact": exact, "target_tokens": tokens, "rows": n}
    out["full_minus_local_word_accuracy"] = out["full"]["word_accuracy"] - out["local"]["word_accuracy"]
    out["local_minus_full_word_nll"] = out["local"]["word_nll"] - out["full"]["word_nll"]
    return out


def mix_same_arch(values):
    result = {}
    k = len(values)
    for mode in ("full", "local"):
        a, n = (fsum(x[mode][name] for x in values) / k for name in ("word_accuracy", "word_nll"))
        result[mode] = {"word_accuracy": a, "word_nll": n, "word_perplexity": exp(n)}
    result["full_minus_local_word_accuracy"] = (result["full"]["word_accuracy"] -
                                                result["local"]["word_accuracy"])
    result["local_minus_full_word_nll"] = result["local"]["word_nll"] - result["full"]["word_nll"]
    return result


def prepare_group_sums(delta, selected, components):
    group_ids, inverse = np.unique(components, return_inverse=True)
    sizes = np.zeros((len(group_ids), len(selected)), dtype=np.int64)
    sums = np.zeros((delta.shape[0], len(group_ids), len(selected), delta.shape[-1]), dtype=np.float64)
    for j, belong in enumerate(selected):
        idx = inverse[belong]
        np.add.at(sizes[:, j], idx, 1)
        for seed in range(delta.shape[0]):
            np.add.at(sums[seed, :, j], idx, delta[seed, belong])
    retained = sizes.sum(axis=1) > 0
    return sizes[retained], sums[:, retained]


def effects(delta, components, cohort_members, b, names):
    n_seeds = delta.shape[0]
    cells = len(cohort_members)
    assert n_seeds == 3 and cells in (1,2)
    assert all(x.dtype==np.bool_ and x.shape==(len(components),) and x.any() for x in cohort_members)
    weights, grouped = prepare_group_sums(delta, cohort_members, components)
    groups_per_cell = (weights > 0).sum(axis=0)
    estimate_split = grouped.sum(axis=1) / weights.sum(axis=0)[None,:,None]
    estimates = estimate_split[:,0] if cells == 1 else estimate_split[:,0] - estimate_split[:,1]
    n_groups, n_draws = len(weights), b["draws"]
    quantile = None
    if all(g >= b["minimum_distinct_groups_for_interval"] for g in groups_per_cell):
        rng = np.random.default_rng(b["seed"])
        seeds = rng.integers(n_seeds, size=(n_draws,n_seeds))
        result = np.empty((n_draws, len(names)), dtype=np.float64)
        for i in range(0, n_draws, 64):
            fit = seeds[i:i+64]
            group = rng.integers(n_groups, size=(len(fit),n_groups))
            chosen = grouped[fit[:,:,None],group[:,None,:]].sum(axis=(1,2))
            totals = weights[group].sum(axis=1)
            assert bool((totals > 0).all())
            per_cell = chosen / (n_seeds * totals[:,:,None])
            result[i:i+len(fit)] = per_cell[:,0] if cells == 1 else per_cell[:,0] - per_cell[:,1]
        quantile = np.quantile(result,[.025,.975],axis=0).T
    return {key: {"paired_kam_minus_dot": float(estimates[:,j].mean()),
                  "descriptive_95": None if quantile is None else quantile[j].tolist(),
                  "paired_seed_values": estimates[:,j].tolist()} for j,key in enumerate(names)}


def analyze(args):
    spec, grade = read(P), read(G)
    outputs, shape, parent, admission = all_outputs(args, spec, grade)
    source, mapping, groups = join_map(args, spec, grade, shape)
    assert source["native_wire_sha256"] == parent["held_wire_sha256"]
    assert source["parent_groups_sha256"] == parent["group_map_sha256"]
    fit_seeds = spec["fit_seeds"]
    names = grade["measure_axes"]
    delta = np.stack([vectors(outputs[f"{s}-lower_lr_kl05-kam"]) - vectors(outputs[f"{s}-lower_lr_kl05-dot"])
                      for s in fit_seeds])
    categories = spec["categories"]
    detail = {}
    for name in grade["eligible_scored_strata"]:
        indices = mapping == categories.index(name)
        support = np.flatnonzero(indices)
        checkpoints = {key: absolute(value, support) for key,value in outputs.items()}
        abs_arch = {"untouched":checkpoints["0-untouched-pretrained"]}
        for variant in ("kam", "dot"):
            abs_arch[variant] = mix_same_arch([checkpoints[f"{seed}-lower_lr_kl05-{variant}"] for seed in fit_seeds])
        detail[name] = {"rows": len(support), "exact_groups": len(set(groups[support])),
                        "absolute_by_architecture": abs_arch,
                        "absolute_by_checkpoint": checkpoints,
                        "paired_contrasts": effects(delta, groups, [indices], spec["bootstrap"], names)}
    select = [mapping == categories.index(k) for k in ("distal_only", "no_exact_occurrence")]
    cross = effects(delta, groups, select, spec["bootstrap"], names)
    receipt = {"experiment":spec["study"],"status":"sealed_source_stratum_grade_complete",
               "verified_scored_checkpoints":len(outputs),
               "all_score_file_hashes_verified_before_join":True,"source_counts_sha256":grade["blind_source_counts_sha256"],
               "private_map_sha256":source["private_map_sha256"],"ordered_category_sha256":source["ordered_category_sha256"],
               "model_score_seal_sha256":args.expected_score_seal, "grade_plan_sha256":sha(G),
               "strata":detail,"source_only_excluded":source["strata"]["crossing_or_unsupported"],
               "primary_descriptive_difference":{n:cross[n] for n in names[2:]},
               "same_between_strata_label":grade["primary_descriptive_reference"],
               "fit_seeds":fit_seeds,"bootstrap":spec["bootstrap"],
               "timing_admitted_before_e164_source_open":bool(admission["go"]),
               "e164_source_rows_and_token_lengths_exact":len(mapping),
               "private_rows_exported":0,"gpu_calls":0}
    save(args.output, receipt)


def fixture():
    # A duplicate group deliberately spans strata so a single bootstrap draw can include
    # both records. Constant effects make the paired analytical contrast exact.
    components = np.asarray([*range(32), 1, *range(32,64)])
    a = np.arange(len(components)) < 32
    b = ~a
    delta = np.full((3,len(components),2), [1.,2.])
    delta[:,b] = [3.,5.]
    q = {"draws":128,"seed":16,"minimum_distinct_groups_for_interval":2}
    point = effects(delta, components, [a,b], q, ["accuracy","nll"])
    assert point["accuracy"]["paired_kam_minus_dot"] == -2.
    assert point["nll"]["descriptive_95"] == [-3.,-3.]
    a_only = effects(delta, components, [a], {**q,"minimum_distinct_groups_for_interval":64}, ["accuracy","nll"])
    assert a_only["accuracy"]["descriptive_95"] is None
    return {"generated_only":True,"shared_document_group_across_strata_checked":True,"low_count_point_only_checked":True}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("parent", "blind", "run", "output"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--expected-score-seal")
    parser.add_argument("--fixture", action="store_true")
    args = parser.parse_args()
    if args.fixture:
        save(args.output, fixture())
    else:
        analyze(args)
