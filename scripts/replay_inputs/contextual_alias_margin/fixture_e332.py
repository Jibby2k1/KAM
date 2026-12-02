"""Standalone E332 generated source geometry, exact rational oracle and tensor replay."""

from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import combinations, product
import json
import math
import platform

import torch


WIDTHS = {48: (3, 9, 15, 21, 27, 33), 80: (4, 15, 26, 37, 48, 59)}
ALIAS, BIT, RECORD, EQUALITY, FIRST, READ, MASK = 32, 44, 46, 47, 48, 49, 50
ROLE_BY_HEAD = (0, 1, 0, 0)
SCALE = 2.8284271247461903
TAU = 1e-5
GRID_QK = (
    ((1, 0), (-1, 0), (1, 0), (1, 0)),
    ((1, 0), (1, 0), (1, 0), (-1, 0)),
    ((1, 1), (-1, 1), (1, 1), (1, -1)),
    ((1, 0), (-2, 0), (0, 1), (0, -2)),
    ((1, 0), (3, 0), (2, 0), (-1, 0)),
    ((1, 1), (1, 0), (0, 2), (-1, 2)),
)


def record_addresses(row):
    starts = tuple(i for i, v in enumerate(row) if v == RECORD)
    assert starts == WIDTHS[len(row)] and row[-1] == READ and row[-4] in (EQUALITY, FIRST)
    by_name = {row[pos + 1]: pos + 2 for pos in starts}
    assert len(by_name) == 6 and all(ALIAS <= name < ALIAS + 12 for name in by_name)
    role_a, role_b = (by_name[name] for name in row[-3:-1])
    assert role_a != role_b
    return (role_a, role_b), tuple(pos + 1 for pos in starts), (True, row[-4] == EQUALITY, False, False)


def answer(row):
    (first, second), _, _ = record_addresses(row)
    a, b = row[first], row[second]
    assert a in (BIT, BIT + 1) and b in (BIT, BIT + 1)
    return int(a == b) if row[-4] == EQUALITY else a - BIT


def exchange(row, i, j):
    value = list(row)
    value[i], value[j] = value[j], value[i]
    return tuple(value)


def mask(row, positions):
    value = list(row)
    for j in positions:
        value[j] = MASK
    return tuple(value)


def differences(left, right):
    return {i for i, (a, b) in enumerate(zip(left, right)) if a != b}


def variant_rows(row):
    addressed, headers, active = record_addresses(row)
    marked = tuple(sorted(index - 1 for index in addressed))
    rest = sorted(set(headers) - set(marked))
    span = marked[1] - marked[0]
    quiet = min(combinations(rest, 2),
                key=lambda p: (abs((p[1] - p[0]) - span),
                               abs(p[0] - marked[0]) + abs(p[1] - marked[1]), p))
    swapped = exchange(row, *marked)
    sham = exchange(row, *quiet)
    erased_original, erased_swapped = mask(row, marked), mask(swapped, marked)
    quiet_mask_original, quiet_mask_swapped = mask(row, quiet), mask(swapped, quiet)
    assert differences(row, swapped) == set(marked)
    assert differences(row, sham) == set(quiet)
    assert differences(row, erased_original) == differences(swapped, erased_swapped) == set(marked)
    assert differences(row, quiet_mask_original) == differences(swapped, quiet_mask_swapped) == set(quiet)
    assert not differences(erased_original, erased_swapped)
    assert differences(quiet_mask_original, quiet_mask_swapped) == set(marked)
    assert all(row[index] == swapped[index] == sham[index] == erased_original[index]
               == quiet_mask_original[index] == quiet_mask_swapped[index] for index in addressed)
    assert all(variant[-4:] == row[-4:] for variant in
               (swapped, sham, erased_original, erased_swapped, quiet_mask_original, quiet_mask_swapped))
    assert record_addresses(swapped)[0] == addressed[::-1] and record_addresses(sham)[0] == addressed
    assert record_addresses(swapped)[2] == record_addresses(sham)[2] == active
    return swapped, marked, quiet, active


def original_b64(width):
    rows = []
    for group in range(8):
        positions = WIDTHS[width]
        names = tuple(ALIAS + (slot + group) % 12 for slot in range(6))
        base = [(p * 3 + group * 7 + width) % 32 for p in range(width)]
        for slot, (s, name) in enumerate(zip(positions, names)):
            base[s:s + 3] = [RECORD, name, BIT + (slot % 2)]
        a, b = (group * 2) % 6, (group * 2 + 3) % 6
        for task, first, second in product((EQUALITY, FIRST), (0, 1), (0, 1)):
            row = base.copy()
            row[-4:] = [task, names[a], names[b], READ]
            row[positions[a] + 2], row[positions[b] + 2] = BIT + first, BIT + second
            rows.append(tuple(row))
    assert len(rows) == 64
    return rows


def flip_bits(row):
    value = list(row)
    for p in WIDTHS[len(row)]:
        value[p + 2] = 2 * BIT + 1 - value[p + 2]
    return tuple(value)


def new_tensors(width, original, swapped):
    q = torch.zeros((2, 2, 64, 4, 8), dtype=torch.bfloat16)
    key = torch.zeros((2, 2, 64, 4, width, 8), dtype=torch.bfloat16)
    for i, (source, changed) in enumerate(zip(original, swapped)):
        addresses, header_positions, _ = record_addresses(source)
        for h, role in enumerate(ROLE_BY_HEAD):
            a, b = addresses[role], addresses[1 - role]
            q[:, 0, i, h, 0] = 1
            key[:, 0, i, h, a, 0] = 1
            # Noncandidate alias header keys change in first-layer telemetry.
            for position in header_positions:
                for view, wire in enumerate((source, changed)):
                    key[view, 0, i, h, position, 1] = wire[position] / 8
            q0, q1, d0, d1 = GRID_QK[(i // 8 + h) % len(GRID_QK)]
            for view, (query, diff) in enumerate(((q0, d0), (q1, d1))):
                q[view, 1, i, h, :2] = torch.tensor(query)
                common = (view * 3, -view * 2)
                key[view, 1, i, h, a, :2] = torch.tensor(tuple(x + y for x, y in zip(diff, common)))
                key[view, 1, i, h, b, :2] = torch.tensor(common)
    return q, key


def compact_keys(keys, rows):
    a = torch.empty_like(keys[:, :, :, :, 0, :])
    b = torch.empty_like(a)
    for i, row in enumerate(rows):
        addresses, _, _ = record_addresses(row)
        for h, role in enumerate(ROLE_BY_HEAD):
            a[:, :, i, h] = keys[:, :, i, h, addresses[role], :]
            b[:, :, i, h] = keys[:, :, i, h, addresses[1 - role], :]
    return a, b


def tensor_readout(q, d):
    q, d = q.double(), d.double()
    m = torch.einsum('ilbhd,jlbhd->lbhij', q, d) * SCALE
    dq, dd = q[0] - q[1], d[0] - d[1]
    mq, md = (q[0] + q[1]) / 2, (d[0] + d[1]) / 2
    cq = (dq * md).sum(-1) * SCALE
    ck = (mq * dd).sum(-1) * SCALE
    norm = lambda a: torch.linalg.vector_norm(a, dim=-1)
    qnorm, dnorm = norm(dq), norm(dd)
    budgets = torch.stack((
        qnorm * norm(d[0]) + norm(q[1]) * dnorm,
        qnorm * norm(d[1]) + norm(q[0]) * dnorm,
        qnorm * norm(md) + norm(mq) * dnorm,
    ),dim=-1) * SCALE
    return m, cq, ck, budgets


def rational_readout(q0, q1, d0, d1):
    scale = Fraction.from_float(SCALE)
    inner = lambda left, right: sum(a * b for a, b in zip(left, right))
    qd0 = inner(q0,d0)
    qd1 = inner(q0,d1)
    Qd0 = inner(q1,d0)
    Qd1 = inner(q1,d1)
    # Independent endpoint finite differences average the directional terms.
    qfirst, qlast = qd0 - Qd0, qd1 - Qd1
    kfirst, klast = qd0 - qd1, Qd0 - Qd1
    return ((scale * qd0, scale * qd1, scale * Qd0, scale * Qd1),
            scale * (qfirst + qlast) / 2, scale * (kfirst + klast) / 2)


def rational_budget_covers(q0, q1, d0, d1, required_scaled):
    sub = lambda a,b: [x-y for x,y in zip(a,b)]
    mean = lambda a,b: [(x+y)/2 for x,y in zip(a,b)]
    sq = lambda a: sum(x*x for x in a)
    qdiff, ddiff = sq(sub(q0,q1)), sq(sub(d0,d1))
    t2 = (required_scaled / Fraction.from_float(SCALE))**2
    terms = ((qdiff * sq(d0), sq(q1) * ddiff),
             (qdiff * sq(d1), sq(q0) * ddiff),
             (qdiff * sq(mean(d0,d1)), sq(mean(q0,q1)) * ddiff))
    for a,b in terms:
        remaining = t2 - a - b
        assert remaining <= 0 or remaining**2 <= 4 * a * b


def shuffled_fixture(width):
    for first,second in ((0,1),(1,0),(3,4),(4,3)):
        def key(ordinal):
            message = f"kam-e332-null-v1/{width}/{first}/{second}/{ordinal}".encode("ascii")
            return sha256(message).digest(), ordinal
        ids = tuple(range(16))
        flip = set(sorted(ids,key=key)[:8])
        assert len(flip) == len(set(ids)-flip) == 8
        assert flip == set(sorted(ids[::-1],key=key)[:8])
    return 4


def run_width(width):
    rows = original_b64(width)
    swapped = []
    active = []
    label_controls = Counter()
    for row in rows:
        other, marked, sham, roles = variant_rows(row)
        bit_invariant, after_marked, after_sham, after_mask = variant_rows(flip_bits(row))
        assert (marked, sham, roles) == (after_marked, after_sham, after_mask)
        assert bit_invariant == flip_bits(other)
        a, b = record_addresses(row)[0]
        if row[-4] == EQUALITY:
            assert answer(row) == answer(other)
            label_controls["equality_unchanged"] += 1
        else:
            assert (answer(row) != answer(other)) is (row[a] != row[b])
            label_controls["first_changed" if row[a] != row[b] else "first_unchanged"] += 1
        swapped.append(other)
        active.append(roles)
    q, keys = new_tensors(width, rows, swapped)
    a, b = compact_keys(keys, rows)
    assert torch.equal(q[0,0].view(torch.int16),q[1,0].view(torch.int16))
    for tensor in (a,b):
        assert torch.equal(tensor[0,0].view(torch.int16),tensor[1,0].view(torch.int16))
    assert not torch.equal(keys[0,0].view(torch.int16),keys[1,0].view(torch.int16))
    d = a.double() - b.double()
    m,qterm,kterm,bounds = tensor_readout(q,d)
    score_a = torch.einsum('ilbhd,jlbhd->lbhij',q.double(),a.double()) * SCALE
    score_b = torch.einsum('ilbhd,jlbhd->lbhij',q.double(),b.double()) * SCALE
    near = lambda left,right: torch.testing.assert_close(left,right,atol=1e-12,rtol=1e-13)
    near(m,score_a-score_b)
    near(m[...,0,0]-m[...,1,1],qterm+kterm)
    near(qterm, (m[...,0,0]-m[...,1,0]+m[...,0,1]-m[...,1,1])/2)
    near(kterm, (m[...,0,0]-m[...,0,1]+m[...,1,0]-m[...,1,1])/2)
    restarted,alt_q,alt_k,alt_bounds = tensor_readout(q.flip(0), -d.flip(0))
    near(restarted,-m.flip((-1,-2)))
    near(alt_q,qterm)
    near(alt_k,kterm)
    near(alt_bounds,bounds[..., [1,0,2]])
    strict = (m[...,0,0]>TAU)&(m[...,1,1]<-TAU)
    assert torch.equal(strict, (restarted[...,0,0]>TAU)&(restarted[...,1,1]<-TAU))
    assert not strict[0].any()
    gap = m[...,0,0]-m[...,1,1]
    assert (gap[strict] <= bounds.amin(dim=-1)[strict] + 1e-10).all()
    assert ((bounds[...,2] <= (bounds[...,0]+bounds[...,1])/2 + 1e-10)).all()
    m00, m01, m10, m11 = [m[...,i,j] for i,j in product((0,1),repeat=2)]
    query_both = strict & (m10 < -TAU) & (m01 > TAU)
    key_both = strict & (m01 < -TAU) & (m10 > TAU)
    assert not (query_both & key_both).any()
    measured = torch.tensor(active,dtype=torch.bool)
    interesting = Counter()
    for layer,i,h in product(range(2),range(64),range(4)):
        inputs = tuple(tuple(Fraction.from_float(float(x)) for x in tensor[view,layer,i,h])
                       for tensor in (q,d) for view in (0,1))
        exact_m,exact_q,exact_k = rational_readout(*inputs)
        values = m[layer,i,h].flatten().tolist()
        assert all(math.isclose(x,float(y),abs_tol=1e-12,rel_tol=1e-13) for x,y in zip(values,exact_m))
        assert math.isclose(float(qterm[layer,i,h]),float(exact_q),abs_tol=1e-12)
        assert math.isclose(float(kterm[layer,i,h]),float(exact_k),abs_tol=1e-12)
        both = exact_m[0] > TAU and exact_m[3] < -TAU
        assert both == bool(strict[layer,i,h])
        interesting["exact_head_pairs"] += 1
        if both:
            rational_budget_covers(*inputs, exact_m[0]-exact_m[3])
            interesting["strict_rational_budget_pairs"] += 1
    for name, selection in (("query_robust", query_both), ("key_robust", key_both),
                            ("negative_signed_query_with_strict_reversal", strict & (qterm<0)),
                            ("strict_reversal", strict)):
        interesting[name] = int((selection[1] & measured).sum())
        assert interesting[name] > 0
    interesting["active_head_pairs_per_layer"] = int(measured.sum())
    interesting["balanced_shuffle_strata"] = shuffled_fixture(width)
    return {"b64_rows": len(rows), "class_controls": dict(label_controls), "telemetry_checks": dict(interesting),
            "first_layer_candidate_projection_bytes_unchanged": True,
            "first_layer_noncandidate_header_keys_change": True,
            "all_alias_swaps_and_equal_cardinality_masks_verified": True}


if __name__ == "__main__":
    torch.set_num_threads(1)
    result = {"synthetic_only": True, "native_e322_imports": 0, "checkpoint_gate_or_held_reads": 0,
              "network_or_cluster_calls": 0, "runtime": {"device": "CPU", "python": platform.python_version(),
                                                         "torch": str(torch.__version__)},
              "widths": {str(width):run_width(width) for width in WIDTHS}}
    print(json.dumps(result,sort_keys=True,separators=(",",":")))
