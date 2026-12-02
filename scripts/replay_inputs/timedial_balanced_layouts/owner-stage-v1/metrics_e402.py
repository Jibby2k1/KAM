"""Pure TimeDial rotation, visibility and paired bootstrap arithmetic."""

from collections import Counter

import numpy as np

from common_e402 import MODES, QUESTIONS, SEEDS, SLOTS, require

DRAWS = 20_000
SEED = 402179
PAIRS = ((1, 2), (3, 4), (5, 6))
CONDITIONS = ("full", "options")
SPECIAL = ("02-pooled", "13-pooled", "four-pooled", "all-four")
VIEWS = MODES + tuple(f"{condition}-{kind}" for condition in CONDITIONS for kind in SPECIAL)
PRACTICAL = .02


def ranking(canonical, gold):
    permutations = np.argsort(-canonical, axis=-1, kind="stable")
    scores = np.take_along_axis(canonical, permutations, axis=-1)
    selected = np.take_along_axis(np.broadcast_to(gold, canonical.shape), permutations[..., :2], axis=-1)
    hits = selected.sum(axis=-1, dtype=np.int8)
    return hits, scores[..., 1] == scores[..., 2]


def bootstrap(matrix, groups, draws):
    indices = {}
    group = np.array([indices.setdefault(g, len(indices)) for g in groups], dtype=np.int64)
    sizes = np.bincount(group)
    totals = np.zeros((len(sizes), matrix.shape[1]), dtype=np.float64)
    np.add.at(totals, group, matrix)
    rng = np.random.Generator(np.random.PCG64(SEED))
    chance = np.full(len(sizes), 1/len(sizes), dtype=np.float64)
    panel = []
    for offset in range(0, draws, 128):
        counts = rng.multinomial(len(sizes), chance, size=min(draws-offset,128))
        panel.append((counts.astype(np.float64) @ totals) / (counts @ sizes)[:, None])
    return np.concatenate(panel, axis=0), sizes


def contrast_metrics(accuracy, groups, draws):
    # All effects are integer correctness differences before any division.
    paired = {view: np.stack([accuracy[view][k].astype(np.int8) - accuracy[view][d]
                               for k,d in PAIRS], axis=1) for view in VIEWS}
    gap = {}
    for suffix in SPECIAL:
        full, options = f"full-{suffix}", f"options-{suffix}"
        gap[suffix] = accuracy[full].astype(np.int8) - accuracy[options]
        paired[f"visibility-interaction-{suffix}"] = paired[full] - paired[options]
    sums = [row.sum(axis=1, dtype=np.int64) for row in paired.values()]
    versus_base = []
    for view in VIEWS:
        for arm_role, index in (("KAM", 0), ("dot", 1)):
            a = [pair[index] for pair in PAIRS]
            values = accuracy[view][a].astype(np.int8) - accuracy[view][[0]]
            versus_base.append(((view, arm_role), values.sum(axis=0)))
            sums.append(values.sum(axis=0, dtype=np.int64))
    for values in gap.values():
        sums.extend(values)
    matrix = np.stack(sums, axis=1)
    draws_values, sizes = bootstrap(matrix, groups, draws)
    relative_columns = len(paired) + len(versus_base)
    draws_values[:,:relative_columns] /= len(SEEDS)
    limits = np.quantile(draws_values,[.025,.975],axis=0,method="linear").T
    n = len(groups)
    outcome = {}
    for index, (mode, values) in enumerate(paired.items()):
        by_seed = values.sum(axis=0, dtype=np.int64)
        total = int(by_seed.sum())
        signs = int((by_seed > 0).sum())
        outcome[mode] = {"paired_accuracy_difference": total/(n*len(SEEDS)),
                         "paired_95_interval": limits[index].tolist(),
                         "per_seed": dict(zip(map(str,SEEDS),(by_seed/n).tolist(),strict=True)),
                         "strictly_positive_seeds": signs, "at_least_plus_2_points": 50*total >= n*len(SEEDS),
                         "lower_above_zero": bool(limits[index,0] > 0), "at_least_two_favorable_seeds": signs >= 2}
    base = {view: {} for view in VIEWS}
    for j, ((view, arm), values) in enumerate(versus_base, len(paired)):
        base[view][arm] = {"paired_accuracy_difference": int(values.sum())/(n*len(SEEDS)),
                           "paired_95_interval": limits[j].tolist()}
    per_reader = {}
    for j, (suffix, values) in enumerate(gap.items()):
        start = relative_columns+j*len(SLOTS)
        per_reader[suffix] = {model: {"paired_accuracy_difference": float(values[k].mean()),
                                    "paired_95_interval": limits[start+k].tolist()}
                              for k,model in enumerate(SLOTS)}
    return outcome, base, per_reader, sizes


def grade(logits, key, *, n=QUESTIONS, draws=DRAWS):
    ordered = np.asarray(logits,dtype=np.float64)
    require(ordered.shape==(len(SLOTS),n,len(MODES),4) and np.isfinite(ordered).all() and len(key)==n and n>0,
            "invalid_E402_logits_or_key_extent")
    require(type(draws) is int and draws > 0, "invalid_E402_draw_count")
    gold = np.zeros((n,4),dtype=np.bool_)
    for i,row in enumerate(key):
        gold[i,row["gold"]] = True
    require((gold.sum(axis=1)==2).all(),"invalid_E402_gold_pairs")
    hit, boundary, accuracy = {}, {}, {}
    for kind in CONDITIONS:
        modes = [f"{kind}-{r}" for r in range(4)]
        aligned = [ordered[:,:,MODES.index(mode)][...,[(candidate-r)%4 for candidate in range(4)]]
                   for r,mode in enumerate(modes)]
        pooled = {f"{kind}-02-pooled": .5*aligned[0]+.5*aligned[2],
                  f"{kind}-13-pooled": .5*aligned[1]+.5*aligned[3],
                  f"{kind}-four-pooled": np.mean(np.stack(aligned,axis=0),axis=0)}
        for label,prediction in list(zip(modes,aligned,strict=True))+list(pooled.items()):
            hit[label],boundary[label] = ranking(prediction,gold)
            accuracy[label] = hit[label] == 2
        label = f"{kind}-all-four"
        accuracy[label] = np.logical_and.reduce([accuracy[m] for m in modes])
        boundary[label] = np.logical_or.reduce([boundary[m] for m in modes])
    by_reader = {}
    for i,model in enumerate(SLOTS):
        absolute = {}
        for view in VIEWS:
            count = int(accuracy[view][i].sum())
            absolute[view] = {"questions": n, "correct": count, "accuracy": count/n,
                              "boundary_ties": int(boundary[view][i].sum()),
                              "correct_without_boundary_tie": int((accuracy[view][i] & ~boundary[view][i]).sum())}
            if view in hit:
                absolute[view]["top2_overlap_f1"] = int(hit[view][i].sum())/(2*n)
        by_reader[model] = absolute
    absolute = {
        label: {view: int(accuracy[view][indexes].sum())/(n*len(indexes)) for view in VIEWS}
        for label,indexes in (("untouched",[0]),("KAM",[p[0] for p in PAIRS]),("dot",[p[1] for p in PAIRS]))
    }
    paired, versus_base, visibility, group_sizes = contrast_metrics(accuracy,[row["component"] for row in key],draws)
    main = paired["full-four-pooled"]
    interaction = paired["visibility-interaction-four-pooled"]
    passes = all(main[k] for k in ("at_least_plus_2_points","lower_above_zero","at_least_two_favorable_seeds"))
    extra = {
        "primary_full_four_pooled_passes": passes,
        "secondary_visibility_four_pooled_practical_passes": interaction["at_least_plus_2_points"],
        "joint_primary_and_practical_visibility": passes and interaction["at_least_plus_2_points"],
    }
    return {"questions": n, "source_proxy_components": len(group_sizes),
            "maximum_component_size": int(group_sizes.max()),
            "component_size_histogram": dict(sorted(Counter(map(int,group_sizes)).items())),
            "architecture_absolute": absolute, "by_reader": by_reader, "paired_KAM_minus_dot": paired,
            "paired_vs_untouched": versus_base, "per_reader_full_minus_options": visibility, "decision": extra,
            "bootstrap": {"draws": draws, "seed": SEED, "generator": "NumPy PCG64 multinomial",
                          "unit": "whole original E389 source proxy component",
                          "denominator": "actual resampled question count", "fixed_checkpoint_pairs": True}}
