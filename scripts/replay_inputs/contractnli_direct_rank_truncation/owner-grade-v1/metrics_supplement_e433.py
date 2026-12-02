"""Known-template paired metrics and exact unordered-template-pair resampling."""

import numpy as np

import metrics_e430 as parent

METHODS = ("template_direct", "true", "hybrid")
DRAWS = 20_000
TWIN_METRICS = ("strict_exclusive_reversal", "joint_strict_and_both_complete@5")
QUERY_METRICS = ("complete@5", "macro_average_precision")
METRICS = (*TWIN_METRICS, *QUERY_METRICS)


class PairClusters:
    def __init__(self, keys, seed, draws):
        choices = {}
        labels = [choices.setdefault(key, len(choices)) for key in keys]
        self.labels = np.asarray(labels, dtype=np.int64)
        self.counts = np.bincount(self.labels)
        n = len(self.counts)
        parent.need(n > 1 and len(keys) > 1 and draws > 1, "e433-valid-template-pair-cluster-count")
        rng = np.random.Generator(np.random.PCG64(seed))
        self.sample = rng.multinomial(n, np.full(n, 1. / n), size=draws)
        self.denominator = self.sample @ self.counts
        rng_seed = np.random.Generator(np.random.PCG64(seed + 1))
        seeds = len(parent.SEEDS)
        self.reseed = rng_seed.multinomial(seeds, np.full(seeds, 1. / seeds), size=draws)

    def interval(self, delta):
        parent.need(delta.shape == (len(parent.SEEDS), len(self.labels)) and np.isfinite(delta).all(),
                    "e433-template-pair-interval-alignment")
        cluster = np.stack([np.bincount(self.labels, weights=x, minlength=len(self.counts)) for x in delta])
        crossed_by_seed = (100. * (self.sample @ cluster.T)) / self.denominator[:, None]
        base = crossed_by_seed.mean(axis=1)
        crossed = (crossed_by_seed * self.reseed).sum(axis=1) / len(parent.SEEDS)
        cluster_mean = cluster.mean(axis=0)
        leave_one = 100. * (cluster_mean.sum() - cluster_mean) / (len(self.labels) - self.counts)
        return {"point_pp": float(delta.mean() * 100.), "per_seed_pp": (100. * delta.mean(axis=1)).tolist(),
                "paired_template_pair95_pp": np.quantile(base, [.025, .975]).tolist(),
                "crossed_template_pair_seed95_pp": np.quantile(crossed, [.025, .975]).tolist(),
                "paired_template_pair_one_sided_lower95_pp": float(np.quantile(base, .05)),
                "crossed_template_pair_seed_one_sided_lower95_pp": float(np.quantile(crossed, .05)),
                "leave_one_template_pair_range_pp": [float(leave_one.min()), float(leave_one.max())],
                "favorable_seed_count": int((delta.mean(axis=1) > 0.).sum())}


def scored_axes(direct, original):
    roster = parent.roster_indices()
    return np.concatenate((direct, original[roster["true"]], original[roster["hybrid"]]), axis=0)


def known_metrics(scores, offsets, ranks, twins):
    n = len(twins)
    parent.need(len(offsets) == 2 * n + 1 and scores.shape == ranks.shape == (11, int(offsets[-1]))
                and len(parent.SEEDS) == 5 and np.isfinite(scores).all(), "e433-comparison-score-shape")
    raw = {key: [] for key in METRICS}
    counts = {key: [] for key in ("strict_tied_twins", "strict_tied_comparisons", "tied_whole_pool_endpoints",
                                   "top5_cutoff_tied_endpoints")}
    for i, twin in enumerate(twins):
        lo, mid, hi = offsets[2*i:2*i+3]
        a, b = set(twin.support_a), set(twin.support_b)
        own, rival = sorted(a - b), sorted(b - a)
        parent.need(mid - lo == hi - mid and bool(own) and bool(rival), "e433-original-exclusive-coordinates")
        sa, sb = scores[:, lo:mid], scores[:, mid:hi]
        ra, rb = ranks[:, lo:mid], ranks[:, mid:hi]
        ea, eta = parent.endpoint(sa, ra, twin.support_a)
        eb, etb = parent.endpoint(sb, rb, twin.support_b)
        passed_a, ties_a = parent.trait(sa, own, rival)
        passed_b, ties_b = parent.trait(sb, rival, own)
        strict = passed_a & passed_b
        raw["strict_exclusive_reversal"].append(strict)
        raw["joint_strict_and_both_complete@5"].append(strict & ea["complete@5"] & eb["complete@5"])
        for name in QUERY_METRICS:
            raw[name].extend((ea[name], eb[name]))
        counts["strict_tied_twins"].append((ties_a + ties_b) > 0)
        counts["strict_tied_comparisons"].append(ties_a + ties_b)
        counts["tied_whole_pool_endpoints"].extend((eta["endpoint_with_exact_score_tie_anywhere"],
                                                  etb["endpoint_with_exact_score_tie_anywhere"]))
        for face, order in ((sa, ra), (sb, rb)):
            if order.shape[1] <= 5:
                counts["top5_cutoff_tied_endpoints"].append(np.zeros(len(face), dtype=bool))
                continue
            boundary = np.take_along_axis(face, order[:, 4:6], axis=1)
            counts["top5_cutoff_tied_endpoints"].append(boundary[:, 0] == boundary[:, 1])
    return ({k: np.stack(v, axis=1) for k, v in raw.items()},
            {k: np.stack(v, axis=1) for k, v in counts.items()})


def lanes(values):
    return {METHODS[0]: values[:5], METHODS[1]: values[5:10], METHODS[2]: values[10:]}


def supplement(direct_scores, original_scores, offsets, direct_ranks, original_ranks,
               twins, template_pairs, role, *, draws=DRAWS):
    n = len(twins)
    parent.need(role in ("test", "dev") and len(template_pairs) == n, "e433-supplement-census-dimensions")
    joint_scores = scored_axes(direct_scores, original_scores)
    joint_ranks = scored_axes(direct_ranks, original_ranks)
    raw, ties = known_metrics(joint_scores, offsets, joint_ranks, twins)
    primary_seed = 433091 if role == "test" else 433191
    clusters = PairClusters(template_pairs, primary_seed, draws)
    original_docs = parent.Bootstrap([t.group for t in twins], parent.BOOTSTRAP + (100 if role == "dev" else 0), draws)
    outcomes = {}
    for name, values in raw.items():
        unscaled = name in TWIN_METRICS
        row = values if unscaled else values.astype(np.float64).reshape(11, n, 2).mean(axis=2)
        by_model, raw_by_model = lanes(row), lanes(values)
        compared = {}
        for comparison in ("true", "hybrid"):
            diff = by_model["template_direct"].astype(np.float64) - by_model[comparison]
            compared["template_direct_minus_" + comparison] = {
                "primary": clusters.interval(diff), "original_document_cluster_sensitivity": original_docs.interval(diff)}
        outcomes[name] = {
            "units": "twins" if unscaled else "endpoints", "rows": values.shape[1],
            "methods": {method: {"pooled": float(x.mean()), "row_means_by_seed": x.mean(axis=1).tolist(),
                                 "row_sums_by_seed": x.sum(axis=1, dtype=np.float64).tolist()}
                        for method, x in raw_by_model.items()}, "comparisons": compared}
    return {"outcomes": outcomes,
            "exact_ties": {m: {arm: a.sum(axis=1).tolist() for arm, a in lanes(values).items()}
                           for m, values in ties.items()},
            "bootstrap": {"draws": draws, "template_pair_seed": primary_seed,
                          "seed_resample_seed_delta": 1, "observed_documents": n,
                          "observed_template_pair_clusters": len(clusters.counts),
                          "largest_template_pair_cluster_documents": int(clusters.counts.max()),
                          "original_document_cluster_seed": parent.BOOTSTRAP + (100 if role == "dev" else 0),
                          "estimand": "original document or endpoint equal weights",
                          "cluster_scope": "exact unordered token pair; common single hypotheses may span clusters"}}
