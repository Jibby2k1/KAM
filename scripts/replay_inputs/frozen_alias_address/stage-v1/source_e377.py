"""Generated width-48 address carriers, independent parsing, and source custody."""
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np

from replay_scope_e377 import BATCH, BITS, CONTEXTS, SEEDS, domain_roles, placements


WIDTH = 48
ALIAS = 32
VALUE = 44
RECORD = 46
FIRST = 48
READ = 49
CANARY_SEED = 377199
LAYOUT = (2, 2, 4)  # query order, physical header assignment, physical bit view
GLOSSARY_SOURCES = CONTEXTS["calibration"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(value):
    return sha256(value).hexdigest()


def array_pin(value):
    a = np.ascontiguousarray(value)
    return digest(f"{a.shape}|{a.dtype.str}|".encode("ascii") + a.tobytes())


def row_digests(x):
    return {sha256(row.tobytes()).digest() for row in x.reshape(-1, WIDTH)}


def rng(seed, part, component, ordinal):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([377239, seed, part, component, ordinal, WIDTH])))


@dataclass(frozen=True)
class Deck:
    """Reader receives only `wire`. The other fields stay in scorer custody."""
    wire: np.ndarray
    target: np.ndarray
    sham: np.ndarray
    answer: np.ndarray
    equal: np.ndarray
    components: np.ndarray
    ordinals: np.ndarray

    def __len__(self):
        return len(self.wire)

    @property
    def batches(self):
        return len(self) // 4

    def reader_batch(self, i):
        require(0 <= i < self.batches, "E377_reader_batch_outside_frozen_geometry")
        return self.wire[4*i:4*i+4].reshape(BATCH, WIDTH)


def parse_row(row, glossary=False):
    """Plain literal reference, independent of the pair or generator metadata."""
    raw = tuple(map(int, row))
    require(len(raw) == WIDTH and (raw[-4], raw[-1]) == (FIRST, READ),
            "E377_invalid_literal_query_structure")
    starts = tuple(i for i, token in enumerate(raw) if token == RECORD)
    require(tuple(i + 2 for i in starts) == BITS, "E377_invalid_literal_record_slots")
    names = tuple(raw[i+1] for i in starts)
    require(len(set(names)) == 6 and all(ALIAS <= x < ALIAS + 12 for x in names),
            "E377_invalid_literal_record_aliases")
    require(all(raw[pos] in (VALUE, VALUE + 1) for pos in BITS), "E377_invalid_literal_record_bits")
    a, b = raw[-3:-1]
    require(a in names and b in names and a != b, "E377_query_surface_outside_bank")
    used = {i+j for i in starts for j in range(3)} | set(range(44, 48))
    if glossary:
        g0, g1 = raw[36:40], raw[40:44]
        require(g0[0] == g1[0] == 30 and g0[3] == g1[3] == 31 and g0[1] != g1[1]
                and g0[2] != g1[2] and {g0[1], g1[1]} == {a, b} and {g0[2], g1[2]} <= set(names)
                and {g0[1], g1[1]}.isdisjoint((g0[2], g1[2])), "E377_invalid_visible_glossary")
        mapping = {g[1]: g[2] for g in (g0, g1)}
        a, b = mapping[a], mapping[b]
        used.update(range(36, 44))
    require(all(0 <= t < ALIAS for i, t in enumerate(raw) if i not in used),
            "E377_nonfiller_in_unstructured_region")
    t, u = BITS[names.index(a)], BITS[names.index(b)]
    s = min((p for p in BITS if p not in (t,u)), key=lambda p: (abs(p-t), p))
    return t, s, raw[t] - VALUE, raw[t] == raw[u]


def literal_context(edge, seed, component, ordinal, p0, p1):
    gen = rng(seed, 1, component, ordinal)
    names = gen.permutation([i for i in range(12) if i not in edge])[:4]
    stock = gen.integers(0, ALIAS, size=WIDTH, dtype=np.uint8)
    stock[-4], stock[-1] = FIRST, READ
    positions = np.asarray(BITS)
    stock[positions-2] = RECORD
    remaining = [i for i in range(6) if i not in (p0,p1)]
    stock[positions[remaining]-1] = names + ALIAS
    stock[positions] = gen.integers(0,2,size=6,dtype=np.uint8) + VALUE
    stock[positions[p0]-1], stock[positions[p1]-1] = edge[0] + ALIAS, edge[1] + ALIAS
    rows = np.broadcast_to(stock, (*LAYOUT, WIDTH)).copy()
    rows[0, :, :, -3:-1] = (edge[0] + ALIAS, edge[1] + ALIAS)
    rows[1, :, :, -3:-1] = (edge[1] + ALIAS, edge[0] + ALIAS)
    rows[:, 1, :, positions[p0]-1], rows[:, 1, :, positions[p1]-1] = edge[1]+ALIAS, edge[0]+ALIAS
    rows[..., positions[p0]] = np.array([0,0,1,1], dtype=np.uint8) + VALUE
    rows[..., positions[p1]] = np.array([0,1,0,1], dtype=np.uint8) + VALUE

    # Independent manufacturing law. The literal sidecar decoder must match it.
    targets = np.empty(LAYOUT, dtype=np.uint8)
    for query in range(2):
        for swapped in range(2):
            targets[query,swapped,:] = positions[(p0,p1)[query ^ swapped]]
    return rows, targets


def sidecars(wires, components, ordinals, *, glossary=False):
    n = len(wires)
    require(wires.shape == (n, *LAYOUT, WIDTH) and n % 4 == 0 and wires.dtype == np.uint8,
            "E377_reader_physical_batch_layout")
    parsed = np.array([parse_row(row, glossary) for row in wires.reshape(-1,WIDTH)], dtype=np.uint8)
    parsed = parsed.reshape(n,*LAYOUT,4)
    return Deck(wires, *(np.ascontiguousarray(parsed[...,i]) for i in range(4)),
                np.asarray(components, dtype="<i2"), np.asarray(ordinals, dtype="<i2"))


def literal_role(role):
    require(role in {"canary","probe_fit","calibration"}, "E377_final_wire_factory_requires_separate_release")
    scope = domain_roles()
    if role == "canary":
        recipe = [(0, scope["probe_fit"][0], i, i, (i+1)%6) for i in range(4)]
        seed = CANARY_SEED
    else:
        count = CONTEXTS[role]
        recipe = [(comp, edge, n, a, b) for comp, edge in enumerate(scope[role])
                  for n,(a,b) in enumerate(placements(count))]
        seed = SEEDS[role]
    builds = [literal_context(edge,seed,comp,ordinal,a,b) for comp,edge,ordinal,a,b in recipe]
    wires = np.stack([x[0] for x in builds])
    expected = np.stack([x[1] for x in builds])
    y = sidecars(wires, [r[0] for r in recipe], [r[2] for r in recipe])
    require(np.array_equal(expected, y.target), "E377_independent_literal_address_audit")
    verify_views(y)
    return y


def diff_indices(a, b):
    return np.flatnonzero(a != b).tolist()


def verify_views(deck):
    x = deck.wire
    t = deck.target
    require(len(row_digests(x)) == len(x)*16, "E377_literal_role_duplicate_byte_row")
    require(np.array_equal(t[:,0,0], t[:,1,1]) and np.array_equal(t[:,0,1],t[:,1,0])
            and np.all(t[:,0,0]!=t[:,1,0]) and np.all(np.isin(t,BITS)) and np.all(np.isin(deck.sham,BITS))
            and np.all(deck.sham!=t), "E377_literal_counterfactual_address_geometry")
    for context, true, response, equal in zip(x,t,deck.answer,deck.equal,strict=True):
        p, q = map(int, (true[0,0,0], true[1,0,0]))
        require(np.array_equal(np.take(context,p,axis=-1), np.broadcast_to([VALUE,VALUE,VALUE+1,VALUE+1],LAYOUT))
                and np.array_equal(np.take(context,q,axis=-1), np.broadcast_to([VALUE,VALUE+1,VALUE,VALUE+1],LAYOUT)),
                "E377_incomplete_physical_quartet")
        for query in range(2):
            for world in range(2):
                for view in range(4):
                    row = context[query,world,view]
                    flips = (p-1,q-1)
                    require(diff_indices(row,context[query,1-world,view]) == sorted(flips)
                            and diff_indices(row,context[1-query,world,view]) == [45,46]
                            and response[query,world,view] == row[true[query,world,view]]-VALUE
                            and equal[query,world,view] == (row[p]==row[q]), "E377_literal_counterfactual_changed_extra_field")


def glossary_controls(literal):
    """Two generated visible mappings. This constructor does not select a study final carrier."""
    x = literal.wire
    new = [x.copy(), x.copy()]
    for i, row in enumerate(x[:,0,0,0]):
        a, b = map(int,row[-3:-1])
        names = [int(row[position-1]) for position in BITS]
        u,v = rng(SEEDS["gloss_surface"],1,int(literal.components[i]),int(literal.ordinals[i])).permutation(
            [z for z in names if z not in (a,b)])[:2].tolist()
        new[0][i,...,36:44] = (30,u,a,31,30,v,b,31)
        new[1][i,...,36:44] = (30,u,b,31,30,v,a,31)
        for array in new:
            array[i,0,...,45:47] = (u,v)
            array[i,1,...,45:47] = (v,u)
    base, swapped = (sidecars(a,literal.components,literal.ordinals,glossary=True) for a in new)
    require(np.array_equal(base.target,literal.target)
            and np.array_equal(swapped.target,literal.target[:,::-1])
            and np.array_equal(base.wire[...,:36],x[...,:36])
            and np.array_equal(swapped.wire[...,:36],x[...,:36])
            and len(row_digests(base.wire)) == len(row_digests(swapped.wire)) == len(literal)*16
            and row_digests(base.wire).isdisjoint(row_digests(swapped.wire)), "E377_glossary_pair_identity")
    for a,b,t,u in zip(base.wire.reshape(-1,WIDTH),swapped.wire.reshape(-1,WIDTH),
                        base.target.flat,swapped.target.flat,strict=True):
        equality = next(p for p in BITS if a[p-1]==a[45])
        require(diff_indices(a,b)==[38,42] and t!=u and equality not in (t,u)
                and a[45]==b[45] and a[46]==b[46], "E377_glossary_raw_equality_or_pair_locality")
    return base, swapped


def role_summary(deck):
    rows = len(deck.wire) * 16
    return {"base_contexts":len(deck), "rows":rows, "B64":deck.batches,
            "reader_wire_sha256":array_pin(deck.wire),
            "scorer_array_sha256":{name:array_pin(getattr(deck,name)) for name in
                ("target","sham","answer","equal","components","ordinals")}}


def write_bytes(path, payload):
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


def write_json(path, value):
    write_bytes(path,(json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+"\n").encode())


def write_array(path, value):
    descriptor = os.open(path, os.O_WRONLY|os.O_CREAT|os.O_EXCL, 0o600)
    with os.fdopen(descriptor,"wb") as stream:
        np.save(stream,value,allow_pickle=False)
        stream.flush()
        os.fsync(stream.fileno())


def project_development(output, frozen_parents, allowed_prior_development):
    """Publish distinct owner reader/scorer files after independently verifying all counts."""
    decks = {role:literal_role(role) for role in ("probe_fit","calibration")}
    rowsets = {role:row_digests(deck.wire) for role,deck in decks.items()}
    require(rowsets["probe_fit"].isdisjoint(rowsets["calibration"]), "E377_development_roles_reused_wire")
    overlaps = {role:{name:len(s&prior) for name,prior in allowed_prior_development.items()}
                for role,s in rowsets.items()}
    require(not any(v for table in overlaps.values() for v in table.values()),
            "E377_verified_prior_development_exact_duplicate")
    require(len(decks["probe_fit"])==360 and len(decks["calibration"])==144,
            "E377_registered_development_rows_incomplete")
    output.mkdir(mode=0o700)
    (output/"reader").mkdir(mode=0o700)
    (output/"scorer").mkdir(mode=0o700)
    provenance = {"study":"kam-e377-generated-frozen-alias-readability-v1",
                  "status":"development_source_projected",
                  "parent_source":frozen_parents,
                  "generated_role_summary":{role:role_summary(deck) for role,deck in decks.items()},
                  "prior_readily_reconstructed_nonheld_exact_row_counts":
                      {name:len(x) for name,x in allowed_prior_development.items()},
                  "prior_checked_intersection_counts":overlaps,
                  "between_new_development_roles_overlap_rows":0,
                  "symbolic_source_oracle_independently_exact":dict.fromkeys(decks,True),
                  "final_role_materialized":False,"old_held_role_materialized":False,
                  "reader_and_scorer_physically_separate":True}
    for name,deck in decks.items():
        write_array(output/"reader"/f"{name}.npy",deck.wire)
        role = output/"scorer"/name
        role.mkdir(mode=0o700)
        for field in ("target","sham","answer","equal","components","ordinals"):
            write_array(role/f"{field}.npy",getattr(deck,field))
    write_json(output/"source.safe.json",provenance)
    return provenance
