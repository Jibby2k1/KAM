"""Owner-only FinQA crossover and ordinary ranking audit of closed E426 and E424 seals."""

from argparse import ArgumentParser
from collections import Counter
from io import BytesIO
from pathlib import Path

import numpy as np

from blend_e426 import (BLIND_PINS, OWNER_PIN, PROTOCOL, RANK_OUT_FIELDS, STUDY, read_selection, verify_stage)
from e424_features import NATIVE
from e424_io import Stop, encode, need, pin, read_bytes, stable_json, write_new
from e424_owner_source import RANK_ROWS, native_keys, source
from e426_data import add_role_flags, read_role, read_score_arrays
from e426_model import cosine_logits, design, linear_score, stable_ranking

BOOTSTRAP_SEED = 426211
DRAWS = 20_000
TIE_SALTS = tuple(range(426301, 426333))
E424_STAGE = "55e120d3d8e28044fb56ebd636bf0a0e2504e650a1535d3e1a77c66cf6fcda2d"
E424_PROTOCOL = "5c657dce17cd97b8c4def52893b29dafd3e7fb771424d4532a59599bbe349fdf"
E424_STUDY = "kam-finqa-evidence-rank-e424-v1"
TRUE_INDEX = [i for i, (name, _) in enumerate(RANK_ROWS) if name == "true"]
PRIOR_INDEX = [i for i, (name, _) in enumerate(RANK_ROWS) if name == "query_blind"]
DENSE_KEYS = {"token_receipt_sha256", "encoding_receipt_sha256", "tokens_sha256", "features_sha256",
              "blind_input_sha256", "source_safe_sha256"}


def release_inputs(args, dev, blend_selection, lexical, stage_pin):
    scope = dev.scope
    candidates = int(dev.offsets[-1])
    blend = stable_json(read_bytes(args.blend_rank_dir / "rank.safe.json",
                                  args.blend_rank_sha256, 64 * 1024, private=False))
    archived = stable_json(read_bytes(args.e424_rank_dir / "rank.safe.json",
                                     args.e424_rank_sha256, 64 * 1024, private=False))
    parent = stable_json(read_bytes(args.e424_selection_dir / "selection.safe.json",
                                    args.e424_selection_sha256, 512 * 1024, private=False))
    all_dev_pins = {**dev.pins, **lexical}
    del all_dev_pins[OWNER_PIN]
    need(set(blend) == RANK_OUT_FIELDS and blend["study"] == STUDY
         and blend["protocol_sha256"] == PROTOCOL and blend["stage_sha256"] == stage_pin
         and blend["selection_sha256"] == args.selection_sha256
         and blend["native_gold_opened"] is False and blend["dev"] == all_dev_pins
         and set(blend["dev"]) == BLIND_PINS
         and blend["rows"] == scope.questions and blend["candidates"] == candidates,
         "e426-sealed-blend-or-role")
    need(parent["study"] == E424_STUDY and parent["protocol_sha256"] == E424_PROTOCOL
         and parent["stage_sha256"] == E424_STAGE and parent["native_dev_opened"] is False
         and archived["study"] == E424_STUDY and archived["protocol_sha256"] == E424_PROTOCOL
         and archived["stage_sha256"] == E424_STAGE
         and archived["selection_sha256"] == args.e424_selection_sha256
         and all(archived[key] == dev.pins[key] for key in DENSE_KEYS)
         and archived["native_gold_opened"] is False and archived["rows"] == scope.questions
         and archived["candidates"] == candidates
         and archived["arms"] == [{"arm": a, "seed": s} for a, s in RANK_ROWS],
         "e426-archived-e424-role")
    for role in ("fit", "tuning"):
        need(all(parent[role][key] == blend_selection[role][key] for key in DENSE_KEYS | {OWNER_PIN}),
             "e426-parent-training-role-mismatch")
    rank_blend, order_blend, _ = read_score_arrays(args.blend_rank_dir / "ranking.private.npz",
                                                  blend["ranking_sha256"], 1, np.float64,
                                                  scope.questions, candidates)
    rank_e424, order_e424, _ = read_score_arrays(args.e424_rank_dir / "ranking.private.npz",
                                                archived["ranking_sha256"], len(RANK_ROWS), np.float32,
                                                scope.questions, candidates)
    need(np.array_equal(dev.offsets, order_blend) and np.array_equal(dev.offsets, order_e424),
         "e426-held-rank-coordinate-mismatch")
    checkpoints = parent["checkpoints"]
    e424_states = []
    need(type(checkpoints) is list and len(checkpoints) == len(RANK_ROWS) - 1
         and [(row["arm"], row["seed"]) for row in checkpoints] == RANK_ROWS[1:],
         "e426-e424-state-roster")
    for row in checkpoints:
        if row["arm"] != "true":
            continue
        expected = f"true-{row['seed']}.npz"
        need(row["filename"] == expected and pin(row["state_sha256"]), "e426-e424-checkpoint-id")
        raw = read_bytes(args.e424_selection_dir / "checkpoints" / expected,
                         row["state_sha256"], 2 * 1024**2)
        with np.load(BytesIO(raw), allow_pickle=False) as values:
            need(len(values.files) == 2 and set(values.files) == {"u", "v"}, "e426-e424-state-arrays")
            state = {key: values[key] for key in values.files}
        need(all(a.shape == (scope.dimension, 16) and a.dtype == np.float32 and np.isfinite(a).all()
                 for a in state.values()), "e426-e424-state-numeric")
        e424_states.append(state)
    return rank_blend[0], rank_e424, e424_states


def local_bounds(scores, gold, epsilon):
    if len(gold) > 3:
        return 0, 0
    rivals = np.arange(len(scores))
    lower, upper = 1, 1
    for i in gold:
        others = scores[rivals != i]
        lower *= int(np.count_nonzero(others + epsilon >= scores[i] - epsilon) <= 2)
        upper *= int(np.count_nonzero(others - epsilon > scores[i] + epsilon) <= 2)
    return lower, upper


def top(scores, priority):
    return np.lexsort((priority, -scores))


def contains(ranking, gold):
    return int(gold <= set(ranking[:3]))


def margin(scores, own, rival):
    return float(min(scores[i] for i in own) - max(scores[j] for j in rival))


def boundary_tie(scores, ranking):
    return int(len(scores) > 3 and scores[ranking[2]] == scores[ranking[3]])


def diagnostics(sa, sb, ga, gb, ea, eb, priority):
    own, rival = ga - gb, gb - ga
    ma, mb = margin(sa, own, rival), margin(sb, rival, own)
    ra, rb = top(sa, priority), top(sb, priority)
    a, b, ac, bc = contains(ra, ga), contains(rb, gb), contains(rb, ga), contains(ra, gb)
    low_a, high_a = local_bounds(sa, ga, ea)
    low_b, high_b = local_bounds(sb, gb, eb)
    low_ac, high_ac = local_bounds(sb, ga, eb)
    low_bc, high_bc = local_bounds(sa, gb, ea)
    strict = int(ma > 0. and mb > 0.)
    strict_lo = int(ma > 2. * ea and mb > 2. * eb)
    strict_hi = int(ma > -2. * ea and mb > -2. * eb)
    return (np.array([(a + b - ac - bc) / 2., strict, strict * a * b, (a + b) / 2., (ac + bc) / 2.]),
            np.array([(low_a + low_b - high_ac - high_bc) / 2., strict_lo, strict_lo * low_a * low_b]),
            np.array([(high_a + high_b - low_ac - low_bc) / 2., strict_hi, strict_hi * high_a * high_b]),
            (int(ma == 0. or mb == 0.), int(boundary_tie(sa, ra) or boundary_tie(sb, rb))))


class ClusterBootstrap:
    def __init__(self, components, draws, seed):
        sizes = np.unique(components, return_inverse=True, return_counts=True)
        self.index, self.sizes = sizes[1:]
        self.groups = len(self.sizes)
        need(self.groups > 1, "e426-report-cluster-count")
        stream = np.random.default_rng(seed)
        probabilities = np.full(self.groups, 1. / self.groups)
        self.tapes = stream.multinomial(self.groups, probabilities, size=draws).astype(np.int32)
        self.sample_size = self.tapes @ self.sizes
        self.draws = draws

    def measure(self, values, crossed=False):
        n = len(self.index)
        row = values.mean(axis=0)
        per_component = np.bincount(self.index, weights=row)
        leave_one = (row.sum() - per_component) / (n - self.sizes)
        interval = np.quantile((self.tapes @ per_component) / self.sample_size, [.025, .975])
        out = {"point_pp": float(100. * row.mean()), "fixed_seed_cluster95_pp": (100. * interval).tolist(),
               "by_seed_pp": (100. * values.mean(axis=1)).tolist(),
               "leave_one_component_range_pp": [100. * float(leave_one.min()), 100. * float(leave_one.max())],
               "nonzero_fixed_seed_mean_rows": int(np.count_nonzero(row)),
               "nonzero_rows_by_seed": np.count_nonzero(values, axis=1).tolist()}
        if crossed:
            stream = np.random.default_rng(BOOTSTRAP_SEED + 2)
            nc = values.shape[0]
            counts = stream.multinomial(nc, np.full(nc, 1. / nc), size=self.draws)
            by_seed = np.column_stack([self.tapes @ np.bincount(self.index, weights=group) for group in values])
            values_crossed = (by_seed * counts).sum(axis=1) / (nc * self.sample_size)
            out["crossed_seed_cluster95_pp"] = (100. * np.quantile(values_crossed, [.025, .975])).tolist()
        return out


def brackets(scores, offsets, errors):
    row = []
    for lo, hi, error in zip(offsets[:-1], offsets[1:], errors, strict=True):
        row.append(max(1e-5 * max(1., float(np.ptp(scores[lo:hi]))), float(error)))
    return row


def compare_ordinary(scores, offsets, epsilon, gold, comp, draws):
    methods, rows = len(scores), len(gold)
    out = {name: np.empty((methods, rows), dtype=np.float64)
           for name in ("complete_at_3", "recall_at_3", "complete_at_5", "recall_at_5")}
    lower, upper, ties = (np.empty((methods, rows), np.int8) for _ in range(3))
    for j, (lo, hi, support) in enumerate(zip(offsets[:-1], offsets[1:], gold, strict=True)):
        for i, row in enumerate(scores):
            values = row[lo:hi]
            ranks = np.argsort(-values, kind="stable")
            for k in (3, 5):
                hit = len(support.intersection(ranks[:k]))
                out[f"complete_at_{k}"][i, j] = hit == len(support)
                out[f"recall_at_{k}"][i, j] = hit / len(support)
            ties[i, j] = boundary_tie(values, ranks)
            lower[i, j], upper[i, j] = local_bounds(values, support, epsilon[i][j])
    bootstrap = ClusterBootstrap(comp, draws, BOOTSTRAP_SEED)
    contrasts = {key: bootstrap.measure(val[1:] - val[0], crossed=key == "complete_at_3")
                 for key, val in out.items()}
    result = {"scores": {key: values.mean(axis=1).tolist() for key, values in out.items()},
              "true_minus_blend": contrasts, "boundary_exact_ties": ties.sum(axis=1).tolist(),
              "primary_ambiguous_tie_discordance": ((out["complete_at_3"][1:] != out["complete_at_3"][0])
                                                     & (ties[1:].astype(bool) | ties[0].astype(bool))).sum(axis=1).tolist(),
              "adverse_complete_at_3": bootstrap.measure(lower[1:] - upper[0]),
              "favorable_complete_at_3": bootstrap.measure(upper[1:] - lower[0])}
    return result


def compare_twins(scores, offsets, epsilon, gold, components, pairs, prior, draws):
    names = ("crossover_complete_at_3", "strict_exclusive_order", "strict_and_native_complete_at_3",
             "native_complete_at_3", "crossed_complete_at_3")
    groups = [components[a] for a, _ in pairs]
    size = (len(scores), len(pairs))
    original, lower, upper, ties = [np.empty((*size, n)) for n in (5, 3, 3, 2)]
    policies = np.empty((len(TIE_SALTS), *size, 2))
    for j, (a, b) in enumerate(pairs):
        sa, sb = (slice(*offsets[q:q + 2]) for q in (a, b))
        ga, gb = gold[a], gold[b]
        need(np.array_equal(prior[:, sa].view(np.uint32), prior[:, sb].view(np.uint32)),
             "e426-query-blind-repeated-address-score")
        count = sa.stop - sa.start
        priorities = [np.random.default_rng(np.random.SeedSequence([salt, j])).permutation(count)
                      for salt in TIE_SALTS]
        for i, values in enumerate(scores):
            original[i, j], lower[i, j], upper[i, j], ties[i, j] = diagnostics(
                values[sa], values[sb], ga, gb, epsilon[i][a], epsilon[i][b], np.arange(count))
            for n, priority in enumerate(priorities):
                ra, rb = (top(values[sl], priority) for sl in (sa, sb))
                own = contains(ra, ga) + contains(rb, gb)
                crossed = contains(rb, ga) + contains(ra, gb)
                policies[n, i, j] = ((own - crossed) / 2., int(own == 2) * original[i, j, 1])
    bootstrap = ClusterBootstrap(groups, draws, BOOTSTRAP_SEED + 1)
    alternative = 100. * (policies[:, 1:] - policies[:, :1]).mean(axis=(1, 2))
    result = {"scores": {key: original[:, :, i].mean(axis=1).tolist() for i, key in enumerate(names)},
              "true_minus_blend": {key: bootstrap.measure(original[1:, :, i] - original[0, :, i], crossed=i == 0)
                                   for i, key in enumerate(names)},
              "adverse_true_minus_blend": {key: bootstrap.measure(lower[1:, :, i] - upper[0, :, i])
                                          for i, key in enumerate(names[:3])},
              "favorable_true_minus_blend": {key: bootstrap.measure(upper[1:, :, i] - lower[0, :, i])
                                            for i, key in enumerate(names[:3])},
              "exact_ties_exclusive_or_boundary": ties.sum(axis=1).astype(int).tolist(),
              "crossover_tie_discordance": np.count_nonzero((original[1:, :, 0] != original[0, :, 0])
                                                           & (ties[1:].any(axis=2) | ties[0].any(axis=1)), axis=1).tolist(),
              "salt_range_true_minus_blend_pp": {"crossover_complete_at_3": [float(alternative[:, 0].min()),
                                                                            float(alternative[:, 0].max())],
                                                  "strict_and_native_complete_at_3": [float(alternative[:, 1].min()),
                                                                                      float(alternative[:, 1].max())]},
              "query_blind_exact_zero_crossover": True}
    return result


def owner_audit(args):
    verify_stage(args.stage_sha256)
    fit_selection = read_selection(args.selection, args.selection_sha256, args.stage_sha256,
                                   NATIVE["fit"], NATIVE["tuning"])
    dev, lexical, lexical_binding = read_role(args, "dev", NATIVE["official-development"])
    blend, e424, states = release_inputs(args, dev, fit_selection, lexical_binding, args.stage_sha256)
    blend_replay = linear_score(design(dev, lexical), np.asarray(fit_selection["selected"]["coefficients"]))
    need(np.max(abs(blend - blend_replay)) <= 1e-10 * max(1., float(np.max(abs(blend_replay)))),
         "e426-blend-fp64-replay")
    oracle = [blend_replay, *(cosine_logits(dev, factors) for factors in states)]
    scores = np.concatenate([blend[None], e424[TRUE_INDEX]], axis=0)
    errors = [[float(np.max(abs(s[lo:hi] - r[lo:hi])))
               for lo, hi in zip(dev.offsets[:-1], dev.offsets[1:], strict=True)]
              for s, r in zip(scores, oracle, strict=True)]
    need(all(max(e) <= 1e-3 for e in errors), "e426-e424-fp64-reconstruction")
    epsilon = [brackets(s, dev.offsets, e) for s, e in zip(scores, errors, strict=True)]
    receipt = source(args.projection)
    gold, components, pairs = native_keys(args.projection, receipt, dev.offsets)
    validate_targets(dev, gold, components, pairs, receipt)
    ordinary = compare_ordinary(scores, dev.offsets, epsilon, gold, components, DRAWS)
    twins = compare_twins(scores, dev.offsets, epsilon, gold, components, pairs, e424[PRIOR_INDEX], DRAWS)
    primary = ordinary["true_minus_blend"]["complete_at_3"]
    lo, hi = primary["fixed_seed_cluster95_pp"]
    output = {"study": "kam-finqa-owner-crossover-e426-v1", "protocol_sha256": PROTOCOL,
              "stage_sha256": args.stage_sha256, "source_safe_sha256": dev.scope.source,
              "e426_selection_sha256": args.selection_sha256, "e426_rank_sha256": args.blend_rank_sha256,
              "e424_selection_sha256": args.e424_selection_sha256, "e424_rank_sha256": args.e424_rank_sha256,
              "questions": dev.scope.questions, "candidates": int(dev.offsets[-1]),
              "report_components": len(set(components)), "twins": len(pairs),
              "twin_components": len({components[a] for a, _ in pairs}),
              "support_arity_count": dict(Counter(map(len, gold))), "bootstrap_draws": DRAWS,
              "bootstrap_seed": BOOTSTRAP_SEED, "tie_salts": list(TIE_SALTS), "ordinary": ordinary, "twins_audit": twins,
              "fp64_replay_max_delta_by_arm": [max(e) for e in errors], "reported_aggregate_only": True,
              "arm_order": [{"arm": "supervised_blend", "seed": 0},
                            *[{"arm": RANK_ROWS[i][0], "seed": RANK_ROWS[i][1]} for i in TRUE_INDEX]],
              "program_and_answer_keys_opened": False,
              "primary_decision": {"rank16_practical_advantage": primary["point_pp"] >= 3. and lo > 0.
                                   and sum(i > 0. for i in primary["by_seed_pp"]) >= 4,
                                   "practical_equivalence": lo >= -2. and hi <= 2., "blend_positive_advantage": hi < 0.}}
    # JSON report keys are strings, even when the support arity is numeric.
    output["support_arity_count"] = {str(k): v for k, v in output["support_arity_count"].items()}
    print(write_new(args.output, encode(output)))


def validate_targets(dev, gold, components, pairs, receipt):
    need(len(gold) == len(components) == dev.scope.questions and len(pairs) == 123
         and len(set(components)) == receipt["census"]["groups"]["strict_report_components"]
         and len({components[a] for a, _ in pairs}) == 99
         and sum(len(g) > 3 for g in gold) == receipt["census"]["questions_gold_arity_exceeds_three"],
         "e426-owner-denominator")
    need(all(g and min(g) >= 0 and max(g) < cap for g, cap in zip(gold, dev.sizes, strict=True)),
         "e426-owner-support-membership")
    for a, b in pairs:
        sa, sb = (slice(*dev.offsets[i:i + 2]) for i in (a, b))
        ga, gb = gold[a], gold[b]
        need(1 <= len(ga) == len(gb) <= 3 and ga - gb and gb - ga
             and np.array_equal(dev.kref[sa], dev.kref[sb]) and np.array_equal(dev.kinds[sa], dev.kinds[sb])
             and sorted(dev.kinds[sa][list(ga)]) == sorted(dev.kinds[sb][list(gb)]),
             "e426-twin-shared-candidate-identity-or-type")


def main():
    parser = ArgumentParser(description=__doc__)
    add_role_flags(parser, "dev", label=False)
    for role in ("selection", "blend-rank-dir", "e424-rank-dir", "e424-selection-dir", "projection", "output"):
        parser.add_argument("--" + role, type=Path, required=True)
    for role in ("stage", "selection", "blend-rank", "e424-rank", "e424-selection"):
        parser.add_argument("--" + role + "-sha256", required=True)
    try:
        owner_audit(parser.parse_args())
    except Stop as error:
        raise SystemExit(str(error)) from None
    except (OSError, KeyError, TypeError, ValueError):
        raise SystemExit("e426-owner-input-or-custody") from None


if __name__ == "__main__":
    main()
