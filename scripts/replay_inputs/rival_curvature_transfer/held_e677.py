"""Generate and score complete held banks only after immutable fit selection."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import product
from pathlib import Path

from common_e677 import (
    AXIS, CAPS, COMMON, CURVATURE, GADGETS, METHODS, PANEL_COUNT, ROLES, STUDY,
    add, canonical, certificate, digest, draw, known_affine_zero, read_json, require,
    scale, stage, sub,
)
from fit_e677 import IDS, complement, gadgets, reconstruct_objective, sum_vec


LANES = ("axis", "mixed", "transverse")
BANKS_PER_LANE = 8
THRESHOLDS = tuple(F(x) for x in (
    "0", "1/4096", "-1/4096", "1/1024", "-1/1024", "1/256", "-1/256",
    "1/64", "-1/64", "1/32", "-1/32",
))
ZERO = (F(0), F(0))


def load_fit(fitted, fit_sha, stage_sha, protocol):
    receipt = read_json(fitted / "fit.safe.json", fit_sha)
    require(receipt["study"] == STUDY and receipt["status"] == "fit-only-schedules-sealed"
            and receipt["protocol_sha256"] == protocol and receipt["stage_sha256"] == stage_sha
            and receipt["all_gadget_marginals_and_common_hessian_exact"] is True
            and receipt["held_banks_generated"] is False
            and receipt["panels"] == PANEL_COUNT and receipt["conditions"] == 216
            and receipt["schedules_per_condition"] == 70, "fit receipt scope")
    path = fitted / "choices.generated.json"
    require(path.stat().st_size == receipt["choices_bytes"], "fit choice byte count")
    choices = read_json(path, receipt["choices_sha256"])
    fields = {"study", "status", "stage_sha256", "protocol_sha256", "rows"}
    require(set(choices) == fields and all(choices[k] == receipt[k] for k in fields - {"rows"}), "choice binding")
    expected = tuple(product(range(PANEL_COUNT), COMMON, CURVATURE, CAPS))
    require(len(choices["rows"]) == len(expected), "choice condition count")
    collected = []
    for (panel, c, h, r), row in zip(expected, choices["rows"], strict=True):
        cohort = "coherent" if panel < 6 else "competing"
        require(set(row) == {"panel", "common", "curvature", "cap", "cohort",
                             "anchor_positive_weights", "selected"}
                and (row["panel"], row["common"], row["curvature"], row["cap"], row["cohort"])
                == (panel, c, h, r, cohort) and set(row["selected"]) == set(METHODS), "choice identity")
        dirs, common, hess, radius = gadgets(panel), COMMON[c], CURVATURE[h], CAPS[r]
        require([str(v) for v in reconstruct_objective(dirs, common, hess)]
                == row["anchor_positive_weights"], "choice anchor replay")
        solved = {}
        for method in METHODS:
            obs = row["selected"][method]
            require(set(obs) == set(ROLES), "choice role scope")
            for role in ROLES:
                arm = obs[role]
                require(set(arm) == {"roster", "descent", "fit"}, "choice fields")
                roster = tuple(arm["roster"])
                require(len(roster) == 4 and tuple(sorted(set(roster))) == roster
                        and all(type(i) is int and i in IDS for i in roster), "choice roster")
                require(tuple(obs[ROLES[1-ROLES.index(role)]]["roster"]) == complement(roster),
                        "choice complementary roster")
                descent = add(common, sum_vec(scale(1 if i in roster else -1, v)
                                              for i, v in enumerate(dirs)))
                require([str(d) for d in descent] == arm["descent"], "fit gradient replay")
                lo, hi = map(F, arm["fit"]["lambda"])
                fit = certificate(hess, descent, radius, lo, hi)
                require(fit.wire() == arm["fit"], "fit cap certificate replay")
                solved[(method, role)] = (descent, fit)
        collected.append((panel, cohort, c, h, r, solved))
    return collected, receipt["choices_sha256"]


def make_held_bank(panel, lane, bank):
    domain = f"held-{lane}"
    angle = F((-2, -1, 1, 2)[draw(domain, panel, bank, "tilt") % 4], 4)
    b = {"axis": AXIS, "mixed": (angle, F(1)), "transverse": (F(1), F(0))}[lane]
    gains = tuple(F(3+draw(domain, panel, bank, f"gain{i}") % 3, 4) for i in (0, 1))
    tau = THRESHOLDS[draw(domain, panel, bank, "threshold") % len(THRESHOLDS)]
    perm = tuple(sorted(range(4), key=lambda i: (draw(domain, panel, bank, f"pos{i}"), i)))
    raw = (scale(F(1, 2), b), scale(F(-1, 2), b), ZERO, ZERO)
    views = []
    for i, sign in enumerate((1, -1)):
        features = [scale(sign*gains[i], raw[j]) for j in perm]
        prior = [(-sign*tau/2, sign*tau/2, F(-1, 2), F(-1, 2))[j] for j in perm]
        # The complete bank is sorted independently of the label and query orientation.
        views.append((list(zip(features, prior, strict=True)), perm.index(i)))
    identity = {
        "panel": panel, "lane": lane, "bank": bank, "ordered_roles": list(perm),
        "keys": [[str(x) for x in raw[j]] for j in perm], "gains": [str(x) for x in gains],
        "threshold": str(tau),
    }
    return views, identity


def strict_top(rows, truth, hess, radius, descent, cert):
    winner = rows[truth]
    unproved = False
    for j, (feature, base) in enumerate(rows):
        if j == truth:
            continue
        direction, offset = sub(winner[0], feature), winner[1]-base
        margin = cert.value(direction, offset)
        if margin.hi <= 0:
            return "fail"
        if margin.lo <= 0:
            if known_affine_zero(hess, descent, radius, cert, direction, offset):
                return "fail"
            unproved = True
    return "uncertain" if unproved else "pass"


def reciprocal_status(values):
    if "fail" in values:
        return "fail"
    if "uncertain" in values:
        return "uncertain"
    return "pass"


def bounds(status):
    return (int(status == "pass"), int(status != "fail"))


def score_bank(views, hess, radius, descent, cert):
    outcomes = tuple(strict_top(rows, truth, hess, radius, descent, cert) for rows, truth in views)
    return outcomes, reciprocal_status(outcomes)


def run_held(fit, fit_sha, stage_sha, output):
    protocol = stage(stage_sha)
    choices, rank_sha = load_fit(fit, fit_sha, stage_sha, protocol)
    output.mkdir(mode=0o700)
    bank_map = {}
    bank_ids = []
    for panel, lane, bank in product(range(PANEL_COUNT), LANES, range(BANKS_PER_LANE)):
        views, identity = make_held_bank(panel, lane, bank)
        bank_map[(panel, lane, bank)] = views
        bank_ids.append(identity)
    frozen_banks = canonical(bank_ids)
    bank_sha = digest(frozen_banks)
    totals = defaultdict(Counter)
    for panel, cohort, c, h, r, selected in choices:
        hess, radius = CURVATURE[h], CAPS[r]
        for lane, bank, method in product(LANES, range(BANKS_PER_LANE), METHODS):
            views = bank_map[(panel, lane, bank)]
            counter = totals[cohort, c, h, r, lane, method]
            by_role = {}
            for role in ROLES:
                descent, cert = selected[(method, role)]
                rows, pair = score_bank(views, hess, radius, descent, cert)
                counter[f"{role}_top_one_pass"] += rows.count("pass")
                counter[f"{role}_top_one_uncertain"] += rows.count("uncertain")
                counter[f"{role}_reciprocal_pass"] += pair == "pass"
                counter[f"{role}_reciprocal_uncertain"] += pair == "uncertain"
                by_role[role] = bounds(pair)
            counter["paired_reciprocal_difference_lower"] += by_role["plus"][0] - by_role["complement"][1]
            counter["paired_reciprocal_difference_upper"] += by_role["plus"][1] - by_role["complement"][0]
            counter["paired_banks"] += 1
    require(len(totals) == 2*len(COMMON)*len(CURVATURE)*len(CAPS)*len(LANES)*len(METHODS), "held subgroups")
    bool_normalized = all(values["paired_banks"] == 6*BANKS_PER_LANE for values in totals.values())
    require(bool_normalized, "held subgroup denominator")
    receipt = {
        "study": STUDY, "status": "generated-held-complete",
        "stage_sha256": stage_sha, "protocol_sha256": protocol, "fit_sha256": fit_sha,
        "choices_sha256": rank_sha, "independent_banks_sha256": bank_sha,
        "panels": PANEL_COUNT, "novel_banks": len(bank_ids), "complete_candidate_rows_per_bank": 4,
        "queries_per_bank": 2, "conditions": len(choices), "methods": list(METHODS),
        "all_fit_certificates_replayed_before_held_generation": True,
        "score_geometry": {"/".join(k): dict(v) for k, v in sorted(totals.items())},
    }
    safe = canonical(receipt)
    (output / "held.safe.json").write_bytes(safe)
    print(digest(safe))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-sha256", required=True)
    parser.add_argument("--fitted", type=Path, required=True)
    parser.add_argument("--fit-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    run_held(options.fitted, options.fit_sha256, options.stage_sha256, options.output)
