"""Fresh generated first-alias carrier and independent typed source checks."""
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256

import numpy as np


WIDTH, BATCH, ALIAS, BIT, RECORD, FIRST, READ = 48, 64, 32, 44, 46, 48, 49
BIT_POSITIONS = (5, 11, 17, 23, 29, 35)
SEED = 364193
ROLES = {"calibration": (4, 364197, 364199), "assessment": (16, 364211, 364223)}
OLD_SEED_PHASE = ((357193, 357197), (357193, 357211))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def pin(array):
    a = np.ascontiguousarray(array)
    return sha256(f"{a.shape}|{a.dtype.str}|".encode("ascii") + a.tobytes()).hexdigest()


def row_hashes(*arrays):
    return {sha256(r.tobytes()).digest() for a in arrays for r in a.reshape(-1, WIDTH)}


def signed_difference(left, right):
    return tuple(i for i, (l, r) in enumerate(zip(left, right, strict=True)) if l != r)


def literal(row):
    """Independent plain Python parser, separate from vectorized manufacturing."""
    require(len(row) == WIDTH and row[-4] == FIRST and row[-1] == READ,
            "E364_literal_first_alias_suffix")
    starts = tuple(i for i, token in enumerate(row) if token == RECORD)
    require(tuple(i + 2 for i in starts) == BIT_POSITIONS, "E364_literal_record_geometry")
    names = tuple(row[i + 1] for i in starts)
    bits = tuple(row[i + 2] for i in starts)
    require(len(set(names)) == 6 and all(ALIAS <= a < ALIAS + 12 for a in names)
            and all(v in (BIT, BIT + 1) for v in bits), "E364_literal_record_schema")
    unstructured = set(range(WIDTH - 4)) - {i + j for i in starts for j in range(3)}
    require(all(0 <= row[i] < ALIAS for i in unstructured)
            and row[-3] in names and row[-2] in names and row[-3] != row[-2],
            "E364_literal_source_identity_or_fillers")
    t, u = (BIT_POSITIONS[names.index(name)] for name in row[-3:-1])
    other = set(BIT_POSITIONS) - {t, u}
    order = lambda i: (abs(i - t), i)
    sham_address = min(other, key=order)
    earlier = {i for i in other if i < t}
    sham_value = min(earlier or other, key=order)
    return t, u, sham_address, sham_value, row[t] - BIT, row[u] - BIT


@dataclass(frozen=True)
class Carrier:
    # Two directions × contexts × quartet. Only Scorer receives the separate truth.
    wires: np.ndarray
    quiet_wires: np.ndarray
    target: np.ndarray
    sham_address: np.ndarray
    sham_value: np.ndarray
    partner: np.ndarray
    components: np.ndarray
    balanced_swaps: np.ndarray

    @property
    def groups(self):
        return self.wires.shape[1]

    @property
    def nrows(self):
        return self.groups * 4

    def batch(self, direction, offset):
        sl = slice(offset, offset + BATCH)
        keys = (self.wires, self.quiet_wires, self.target,
                self.sham_address, self.sham_value, self.partner)
        flat = tuple(a.reshape(2, self.nrows, *a.shape[3:])[direction, sl] for a in keys)
        return Batch(*(np.ascontiguousarray(a) for a in flat[:-1]),
                     np.ascontiguousarray(flat[-1] - offset))


@dataclass(frozen=True)
class Batch:
    wires: np.ndarray
    quiet_wires: np.ndarray
    target: np.ndarray
    sham_address: np.ndarray
    sham_value: np.ndarray
    partner: np.ndarray


@dataclass(frozen=True)
class Scorer:
    answer: np.ndarray
    equal: np.ndarray


def make_panel(x, y, grammar, *, width=WIDTH):
    groups = len(x)
    require(width == WIDTH and x.shape == (groups, 8, width) and y.shape == (groups, 8)
            and groups > 0 and groups * 4 % BATCH == 0, "E364_group_and_B64_geometry")
    first, second, sham_first = (a[:, 4:] for a in grammar.parse(x, y))
    factual = x[:, 4:].copy()
    mirror = factual.copy()
    row, col = np.arange(groups)[:, None], np.arange(4)
    mirror[row, col, first - 1] = factual[row, col, second - 1]
    mirror[row, col, second - 1] = factual[row, col, first - 1]
    original_quota_mix = (np.arange(groups)[:, None] * 4 + np.arange(4)[None, :])
    wires = np.stack((factual, mirror))
    target, other = np.stack((first, second)), np.stack((second, first))
    costs = np.abs(np.asarray(BIT_POSITIONS)[None, None, None, :] - target[..., None])
    pool = np.asarray(BIT_POSITIONS)[None, None, None, :]
    eligible = (pool != target[..., None]) & (pool != other[..., None])
    earlier = eligible & (pool < target[..., None])
    eligible_value = np.where(earlier.any(-1, keepdims=True), earlier, eligible)
    sham_addr = np.asarray(BIT_POSITIONS)[np.argmin(np.where(eligible, costs, width+1), axis=-1)]
    sham_val = np.asarray(BIT_POSITIONS)[np.argmin(np.where(eligible_value, costs, width+1), axis=-1)]
    require(np.array_equal(sham_addr[0], sham_first), "E364_disagrees_with_parent_address_sham")
    d, i, j = np.arange(2)[:, None, None], np.arange(groups)[None, :, None], np.arange(4)
    quiet = wires.copy()
    quiet[d, i, j, sham_val] = 2 * BIT + 1 - quiet[d, i, j, sham_val]
    bit = wires[d, i, j, target] - BIT
    b2 = wires[d, i, j, other] - BIT
    partner = np.stack((original_quota_mix ^ 2, original_quota_mix ^ 1))
    identity = [tuple(map(int, pair)) for pair in factual[:, 0, -3:-1]]
    component = {key: i for i, key in enumerate(sorted({tuple(sorted(p)) for p in identity}))}
    groups_of = np.array([component[tuple(sorted(pair))] for pair in identity], dtype="<i8")
    swaps = np.zeros(groups, dtype=bool)
    for pair in sorted(set(identity)):
        members = [i for i, cell in enumerate(identity) if cell == pair]
        ranked = sorted(members, key=lambda idx: (
            sha256(f"kam-e364-balanced-probe-v1/{pair[0]}/{pair[1]}/{idx}".encode()).digest(), idx))
        swaps[ranked[:len(ranked)//2]] = True
    panel = Carrier(wires, quiet, target, sham_addr, sham_val, partner, groups_of, swaps)
    scorer = Scorer(bit, bit == b2)
    require(np.array_equal(scorer.answer[0], y[:, 4:]), "E364_parent_factual_decode_disagrees")
    independent_audit(panel, scorer)
    return panel, scorer


def independent_audit(panel, scorer):
    """Check literals, XOR pairing, sham semantics and orientation on every row."""
    target_flip = (2, 1)
    for d in range(2):
        for g in range(panel.groups):
            first_bits, second_bits = [], []
            for j in range(4):
                ref = tuple(map(int, panel.wires[d, g, j]))
                sham = tuple(map(int, panel.quiet_wires[d, g, j]))
                paired_idx = int(panel.partner[d, g, j])
                require(paired_idx == (4 * g + (j ^ target_flip[d]))
                        and int(panel.partner[d].flat[paired_idx]) == 4 * g + j,
                        "E364_partner_not_quartet_involution")
                flip = tuple(map(int, panel.wires[d].reshape(-1, WIDTH)[paired_idx]))
                counterpart = tuple(map(int, panel.wires[1 - d, g, j]))
                t, u, a, q, b, c = literal(ref)
                require((t, a, q) == (panel.target[d, g, j], panel.sham_address[d, g, j],
                                      panel.sham_value[d, g, j])
                        and (b, b == c) == (scorer.answer[d, g, j], scorer.equal[d, g, j])
                        and signed_difference(ref, flip) == (t,)
                        and literal(flip) == (t, u, a, q, 1 - b, c)
                        and signed_difference(ref, sham) == (q,)
                        and literal(sham) == (t, u, a, q, b, c)
                        and signed_difference(ref, counterpart) == tuple(sorted((t-1, u-1)))
                        and literal(counterpart)[:2] == (u, t)
                        and literal(counterpart)[-2:] == (c, b),
                        "E364_typed_donor_or_header_algebra_invalid")
                first_bits.append(b)
                second_bits.append(c)
            expected = ([0, 0, 1, 1], [0, 1, 0, 1])
            require((first_bits, second_bits) == (expected if d == 0 else expected[::-1]),
                    "E364_incomplete_factorial")


def before_source_seal(p, source, geometry, predecessor, e332, auth=None):
    """Exact generated prior-development row exclusions, never materialize old held."""
    import source_e301 as grammar
    import margins_e332

    identity = source.pair_plan(p)
    dev = set(identity["dev"])
    # These are abstract round-robin role memberships, never old held question/target wires.
    require(len(dev) == 12 and not dev.intersection(identity["fit"])
            and not dev.intersection(identity["held"]), "E364_E322_identity_roles_overlap")
    predecessor_seed_fields = ("held_novel_seed","held_familiar_seed","fit_seed","dev_seed","canary_seed")
    prior_e301_seeds = {p["data"][key] for key in predecessor_seed_fields}
    prior_e322_seeds = {p["e322"]["data"][key] for key in ("fit_seed","dev_seed","held_seed","canary_seed")}
    require(SEED not in prior_e301_seeds | prior_e322_seeds and not
            set((SEED, phase) for _, order, wire in ROLES.values() for phase in (order, wire))
            .intersection(OLD_SEED_PHASE), "E364_reused_predecessor_seed_tuple")
    old301_x, old301_y = grammar.panel(p, "dev", WIDTH)
    grammar.parse(old301_x, old301_y)
    old322_x, old322_y = source.development(p, WIDTH)
    grammar.parse(old322_x, old322_y)
    if auth is not None:
        require(grammar.panel_pin(old322_x, old322_y) == auth["nominal_source_roles"]["48"]["wire_sha256"],
                "E364_original_E322_locked_development_identity_changed")
    old332 = margins_e332.build_views(old322_x, old322_y, ordinary=True)
    old357, old357_receipt = predecessor.fresh(p, source, geometry, auth)
    if e332 is not None:
        require(old357_receipt == e332["source"], "E364_old_E357_source_receipt_did_not_reconstruct")
    old = {
        "E301_development": row_hashes(old301_x),
        "E322_development": row_hashes(old322_x),
        "E332_development_variants": row_hashes(*old332.wires.values()),
        "E357_development_variants": row_hashes(*old357.wires),
    }
    current = {}
    panels = {}
    out = {"width": WIDTH, "physical_batch": BATCH, "E301_E322_held_constructed": False,
           "E322_development_fit_and_held_unordered_alias_disjoint": True,
           "E301_E322_held_seed_laws_separate_by_public_config": True,
           "predecessor_generated_development_unique_rows_by_study": {k: len(v) for k, v in old.items()},
           "exclusions": {}, "roles": {}}
    for role, (r, order, wire) in ROLES.items():
        directed = np.repeat(source.directed(identity["dev"]), r, axis=0)
        ordered = grammar.rng(SEED, order, WIDTH).permutation(directed)
        x, y = grammar.materialize(p, ordered, SEED, wire, WIDTH)
        panel, scorer = make_panel(x, y, grammar)
        directions = Counter(map(tuple, ordered.tolist()))
        require(len(directions) == 24 and set(directions.values()) == {r}
                and tuple(np.bincount(panel.components)) == (2*r,)*12,
                "E364_calibration_assessment_count_or_direction_roster_changed")
        hashes = row_hashes(panel.wires, panel.quiet_wires)
        require(len(hashes) == 16 * panel.groups and all(not hashes.intersection(v) for v in old.values())
                and all(not hashes.intersection(v) for v in current.values()),
                "E364_own_role_duplicate_or_predecessor_development_overlap")
        current[role] = hashes
        panels[role] = panel, scorer
        earlier = panel.sham_value < panel.target
        out["exclusions"][role] = {
            "each_prior_study_overlap_rows": {k:len(hashes.intersection(v)) for k,v in old.items()},
            "between_new_roles_overlap_rows": 0,
        }
        out["roles"][role] = {
            "contexts": panel.groups, "unordered_components": 12, "directions": 24,
            "contexts_per_direction": r, "carrier_rows": 2 * panel.nrows,
            "donor_rows_additional": 2 * panel.nrows, "earlier_sham_rows": int(earlier.sum()),
            "later_sham_rows": int((~earlier).sum()), "stock_wire_sha256": pin(panel.wires),
            "additional_quiet_wire_sha256": pin(panel.quiet_wires), "scorer_truth_sha256": pin(scorer.answer),
            "scorer_equal_sha256": pin(scorer.equal),
            "ordered_role_groups_sha256": pin(panel.components),
            "ordered_raw_layout_sha256": pin(np.stack((panel.target,panel.sham_address,
                                                      panel.sham_value,panel.partner)).astype("<i8")),
            "balanced_probe_sign_sha256": pin(panel.balanced_swaps),
        }
    out["all_earlier_sham_component_denominators_positive"] = bool(
        all(np.sum((panels["assessment"][0].sham_value < panels["assessment"][0].target)
                   [:,panels["assessment"][0].components==i]) >0 for i in range(12)))
    require(out["all_earlier_sham_component_denominators_positive"],
            "E364_earlier_sham_has_empty_component")
    return panels, out
