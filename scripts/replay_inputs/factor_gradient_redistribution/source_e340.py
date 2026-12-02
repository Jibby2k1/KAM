"""Pure source geometry and seed custody for the prospective E340 generated roles."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from itertools import combinations, product
import json
from math import gcd
from pathlib import Path
from struct import pack

HERE = Path(__file__).resolve().parent
LOCK_PIN = "eef45eba3bbff60d758928b7a5d4a9bd514289d5f1b965955fe63fb98b5ee911"
CUES = tuple(product(range(2), repeat=4))
LEVELS = tuple(product(range(9), repeat=4))


def need(condition, code):
    if not condition:
        raise ValueError(code)


def digest(blob):
    return sha256(blob).hexdigest()


def file_sha(path):
    return digest(path.read_bytes())


def canonical(payload):
    return (json.dumps(payload, separators=(",", ":"), allow_nan=False, sort_keys=True) + "\n").encode()


def pinned(path, pin):
    blob = path.read_bytes()
    need(digest(blob) == pin, "source_or_plan_pin_changed")
    return json.loads(blob)


def plan():
    lock = pinned(HERE / "LOCK_E340.json", LOCK_PIN)
    need(file_sha(HERE / "PROSPECTIVE_E340.md") == lock["protocol_sha256"], "prospective_pin_changed")
    return lock


def ancestors(root, old_safe, lock):
    pins = lock["ancestors"]
    e320 = root / "parent_e320"
    e290 = e320 / "parent_e290"
    need(file_sha(root / "E337_STAGE.sha256") == pins["e337_manifest_sha256"]
         and file_sha(e320 / "E320_STAGE.sha256") == pins["e320_manifest_sha256"], "parent_stage_pin_changed")
    old = pinned(old_safe, pins["e337_safe_sha256"])
    e337_cfg = pinned(root / "LOCK_E337.json", pins["e337_lock_sha256"])
    e320_cfg = pinned(e320 / "LOCK_E320.json", pins["e320_lock_sha256"])
    e290_cfg = pinned(e290 / "LOCK_E290.json", pins["e290_lock_sha256"])
    need(old["status"] == "completed_development_only" and old["held_roles_read_or_generated"] is False
         and old["original_release_decision_retained"] is False, "closed_parent_scope_unverified")
    return old["source"], e337_cfg, e320_cfg, e290_cfg


def ray(levels):
    center = tuple(x - 4 for x in levels)
    factor = gcd(*center)
    return tuple(x // factor for x in center) if factor else center


def opposite(vector):
    return tuple(-n for n in vector)


def family(vector):
    return vector if next(x for x in vector if x) > 0 else opposite(vector)


def ranked(domain, vector):
    return sha256((domain + "/" + ",".join(map(str, vector))).encode("ascii")).digest(), vector


def role(vector, config):
    index = int.from_bytes(ranked(config["direction_domain"], vector)[0][:8], "big") % 100
    result, = (name for name, (lo, hi) in config["role_edges"].items() if lo <= index < hi)
    return result


def rows_pin(rows):
    h = sha256()
    for row in rows:
        h.update(pack("<" + "q" * len(row), *row))
    return h.hexdigest()


def carrier(rays):
    return [(*cue, *(n + 6 for n in vector), 11) for vector in rays for cue in CUES]


def known_old_groups(by_group, old_balanced, e337_cfg, old_safe):
    choices = {group: sorted(vectors) for group, vectors in by_group.items() if group not in old_balanced}
    order = sorted(choices, key=lambda g: ranked(e337_cfg["group_domain"], g))
    c, a = e337_cfg["calibration_groups"], e337_cfg["assessment_groups"]
    groups = {"calibration": order[:c], "assessment": order[c:c+a]}
    need(len(order) == old_safe["eligible_group_count"] == 1053 and len(old_balanced) == 18
         and old_safe["eligible_antipodal_groups_before_exclusions"] == 1071, "old_scope_size_changed")
    for key in groups:
        chosen = [min(choices[g], key=lambda v: ranked(e337_cfg["orientation_domain"], v))
                  for g in groups[key]]
        need(rows_pin(chosen) == old_safe[key + "_direction_sha256"]
             and rows_pin(carrier(chosen)) == old_safe[key + "_carrier_sha256"],
             "old_E337_direction_or_carrier_commitment_mismatch")
    return set(groups["calibration"] + groups["assessment"])


def all_seed_values(config):
    """Inventory known seeds only from public plans, including closed role seeds."""
    def gather(item):
        if type(item) is int:
            return {item}
        if isinstance(item, list):
            return set().union(*(gather(x) for x in item))
        if isinstance(item, dict):
            return set().union(*(gather(x) for x in item.values()))
        return set()

    if isinstance(config, dict):
        return set().union(*(gather(v) if "seed" in k else all_seed_values(v)
                             for k, v in config.items()))
    if isinstance(config, list):
        return set().union(*(all_seed_values(v) for v in config))
    return set()


def geometry(old_safe, e337_cfg, e320_cfg, e290_cfg, lock):
    parent_seeds = set().union(*(all_seed_values(c) for c in (e290_cfg, e320_cfg, e337_cfg)))
    new_seeds = [*lock["seeds"], lock["generated_canary_seed"], lock["causal_development_seed"],
                 lock["bootstrap_seed"], lock["causal_bootstrap_seed"]]
    need(len(new_seeds) == len(set(new_seeds)) == 9 and not parent_seeds.intersection(new_seeds),
         "registered_rng_overlap")
    # Use only role hashes of denied orientations for exclusion. Never form an old
    # held carrier, response stream, selected row roster or generator.
    admitted = {"fit": [], "development": []}
    for row in LEVELS:
        vector = ray(row)
        item = role(vector, e320_cfg)
        if item in admitted:
            admitted[item].append((row, vector))
    by_group = defaultdict(set)
    for _, vector in admitted["development"]:
        if any(vector):
            by_group[family(vector)].add(vector)
    old_first = admitted["development"][:e320_cfg["support_census"]["first_scalar_tuples"]]
    old_balanced = {family(vector) for _, vector in old_first if any(vector)}
    prior_probe = known_old_groups(by_group, old_balanced, e337_cfg, old_safe)
    prior_reserved = old_balanced | prior_probe

    def no_held_antipode(g):
        return all(role(v, e320_cfg) != "held" for v in (g, opposite(g)))

    pending = sorted((g for g in by_group if g not in prior_reserved and no_held_antipode(g)),
                     key=lambda group: ranked(lock["group_domain"], group))
    c, a, n = (lock[k] for k in ("calibration_groups", "assessment_groups", "causal_development_groups"))
    names = ("calibration", "assessment", "causal_development")
    groups = dict(zip(names, (set(pending[:c]), set(pending[c:c+a]), set(pending[c+a:c+a+n]))))
    need(list(map(len, groups.values())) == [c, a, n], "fresh_group_capacity_miss")
    fresh = set().union(*groups.values())
    fit = [(row, vector) for row, vector in admitted["fit"] if any(vector)
           and family(vector) not in fresh | prior_reserved and no_held_antipode(family(vector))]
    causal = [(row, vector) for row, vector in admitted["development"] if any(vector)
              and family(vector) in groups["causal_development"]]
    groups["fit"] = {family(vector) for _, vector in fit}
    need(fit and causal and all(left.isdisjoint(right) for left, right in combinations(groups.values(), 2))
         and all(g.isdisjoint(prior_reserved) for g in groups.values())
         and all(no_held_antipode(group) for group in set().union(*groups.values())),
         "fresh_role_or_closed_parent_group_overlap")
    need({family(vector) for _, vector in causal} == groups["causal_development"], "causal_support_incomplete")

    directions = {}
    for key, use in (("calibration", pending[:c]), ("assessment", pending[c:c+a])):
        directions[key] = [min(by_group[g], key=lambda v: ranked(lock["orientation_domain"], v)) for g in use]
    probes = {key: carrier(vectors) for key, vectors in directions.items()}
    need(all(len(set(rows)) == len(rows) == len(groups[key]) * 16 for key, rows in probes.items())
         and all(role(v, e320_cfg) == "development" for vectors in directions.values() for v in vectors),
         "probe_cue_law_changed")
    artifact = {
        "fit_levels": [row for row, _ in fit], "causal_development_levels": [row for row, _ in causal],
        "probe_calibration": probes["calibration"], "probe_assessment": probes["assessment"],
    }
    receipt = {
        "study": lock["study"], "lock_sha256": LOCK_PIN,
        "fresh_parent_development_capacity": len(pending),
        "prior_E320_exact_balanced_groups_excluded": len(old_balanced),
        "prior_E337_exact_probe_groups_excluded": len(prior_probe),
        "old_E337_direction_and_carrier_pins_reproduced": True,
        "parent_held_or_antipodes_used": 0, "old_held_carriers_generated_or_read": 0,
        "all_new_role_group_intersections": 0, "new_and_prior_probe_group_intersections": 0,
        "new_registered_and_known_old_seed_intersections": 0,
        "new_registered_seeds": new_seeds,
        "supports": {name: {"groups": len(group), "group_sha256": rows_pin(sorted(group))}
                     for name, group in groups.items()},
        "private_tensor_input_commitments": {
            role_name: {"rows": len(values), "i64le_sha256": rows_pin(values)}
            for role_name, values in artifact.items()},
        "generated_scalar_response_rows": 0,
        "original_fit_directions_may_recur_on_unreserved_training_support": True,
    }
    return artifact, receipt


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--e337-stage", type=Path, required=True)
    parser.add_argument("--e337-safe", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    lock = plan()
    _, receipt = geometry(*ancestors(args.e337_stage, args.e337_safe, lock), lock)
    if args.output:
        with args.output.open("xb") as stream:
            stream.write(canonical(receipt))
    else:
        print(canonical(receipt).decode(), end="")


if __name__ == "__main__":
    main()
