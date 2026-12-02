"""Fresh E394 roles. The prior held round IDs are not derived."""
from hashlib import sha256
import numpy as np

from development_e377 import private_array
from replay_scope_e377 import SOURCE_SALT, placements
from source_e377 import (BITS, LAYOUT, WIDTH, array_pin, literal_context, require, rng,
                         row_digests, sidecars, verify_views, write_array, write_json)

LAYERS=("fit","calibration","literal","gloss")
ROUNDS={"fit":(0,1,2),"calibration":(3,),"literal":(4,5),"gloss":(6,)}
SEED={"fit":394037,"calibration":394051,"literal":394073,"gloss":394087}
GLOSS_SEED=394109
GLOSS_ROLES=("gloss_original","gloss_reversed")
DEV=("fit","calibration")
HELD=("literal",*GLOSS_ROLES)
SIZE={"fit":216,"calibration":72,"literal":144,**dict.fromkeys(GLOSS_ROLES,72)}


def pair_roster():
    order=sorted(range(12),key=lambda a:sha256(f"{SOURCE_SALT}{a}".encode()).digest())
    def round_edges(i):
        require(0<=i<=6,"E394_old_held_pair_ids_never_read")
        values=[(11,i),*((((i+j)%11),((i-j)%11)) for j in range(1,6))]
        return tuple(tuple(sorted((order[p],order[q]))) for p,q in values)
    roles={r:tuple(pair for i in idx for pair in round_edges(i)) for r,idx in ROUNDS.items()}
    require(len(set().union(*(set(v) for v in roles.values())))==42
            and set().union(*map(set,ROUNDS.values()))==set(range(7))
            and all({sum(alias in p for p in pool) for alias in range(12)}=={len(ROUNDS[r])}
                   for r,pool in roles.items()),"E394_fixed_exact_disjoint_pair_roles")
    return roles


def exact_groups(n):
    require(n%12==0,"E394_fixed_component_denominator")
    return np.repeat(np.arange(n//12),12),np.tile(np.arange(12),n//12)


def cohort(role,roster,seed):
    require(role in LAYERS and len(set(roster))==len(roster),"E394_bad_release_scope")
    cases=[(id,j,literal_context(pair,seed,id,j,a,b))
           for id,pair in enumerate(roster) for j,(a,b) in enumerate(placements(12))]
    wires,targets=(np.stack(x) for x in zip(*(x[2] for x in cases),strict=True))
    deck=sidecars(wires,[x[0] for x in cases],[x[1] for x in cases])
    verify_views(deck)
    require(np.array_equal(deck.target,targets) and
            all(np.array_equal(a,b) for a,b in zip((deck.components,deck.ordinals),exact_groups(len(deck)),strict=True)),
            "E394_independent_exact_literal_source_or_ordinal_result")
    return deck


def printed_equality(wire):
    match=wire[...,np.asarray(BITS)-1]==wire[...,45,None]
    require(np.all(match.sum(axis=-1)==1),"E394_literal_shortcut_not_unique")
    return np.asarray(BITS,dtype=np.uint8)[match.argmax(axis=-1)]


def dictionaries(base,seed):
    arrays=[base.wire.copy(),base.wire.copy()]
    for i,row in enumerate(base.wire[:,0,0,0]):
        a,b=map(int,row[45:47])
        candidates=[int(row[position-1]) for position in BITS]
        s,t=rng(seed,1,int(base.components[i]),int(base.ordinals[i])).permutation(
            [x for x in candidates if x not in (a,b)])[:2]
        for wire,mapping in zip(arrays,((a,b),(b,a)),strict=True):
            wire[i,...,36:44]=(30,s,mapping[0],31,30,t,mapping[1],31)
            wire[i,0,...,45:47]=(s,t)
            wire[i,1,...,45:47]=(t,s)
    x,y=(sidecars(w,base.components,base.ordinals,glossary=True) for w in arrays)
    earlier=lambda d:d.wire[...,:36]
    difference=(x.wire!=y.wire).sum(axis=-1)
    equal=printed_equality(x.wire)
    require(np.array_equal(x.target,base.target) and np.array_equal(y.target,base.target[:,::-1])
            and np.array_equal(earlier(x),earlier(base)) and np.array_equal(earlier(y),earlier(base))
            and np.array_equal(x.wire[...,45:47],y.wire[...,45:47])
            and np.array_equal(printed_equality(y.wire),equal)
            and np.all(difference==2) and np.all(x.wire[...,[38,42]]!=y.wire[...,[38,42]])
            and np.all((equal!=x.target)&(equal!=y.target)&(x.target!=y.target)),
            "E394_nonexact_glossary_identity_reversal")
    return x,y


def create(roles):
    roster=pair_roster()
    require(roles in (DEV,HELD),"E394_registered_disjoint_source_phase")
    if roles==DEV:
        final={r:cohort(r,roster[r],SEED[r]) for r in DEV}
    else:
        final={"literal":cohort("literal",roster["literal"],SEED["literal"])}
        d=cohort("gloss",roster["gloss"],SEED["gloss"])
        final.update(dict(zip(GLOSS_ROLES,dictionaries(d,GLOSS_SEED),strict=True)))
    for r,deck in final.items():
        require(len(deck)==SIZE[r] and len(row_digests(deck.wire))==len(deck)*16,
                "E394_exact_registered_source_capacity")
        if r not in GLOSS_ROLES:
            require(np.array_equal(printed_equality(deck.wire),deck.target),"E394_exact_literal_program")
    return final


def project(root,phase,bindings,prior):
    roles=DEV if phase=="dev" else HELD
    require(phase in ("dev","held"),"E394_only_registered_source_phase")
    decks=create(roles)
    current={k:row_digests(d.wire) for k,d in decks.items()}
    crossings={f"{k}/{l}":len(current[k]&current[l]) for i,k in enumerate(roles) for l in roles[i+1:]}
    previous={k:{p:len(values&old) for p,old in prior.items()} for k,values in current.items()}
    require(not any(crossings.values()) and not any(v for row in previous.values() for v in row.values()),
            "E394_checked_source_overlap")
    root.mkdir(mode=0o700)
    for child in ("reader","scorer"):
        (root/child).mkdir(mode=0o700)
    receipt={}
    for r,deck in decks.items():
        d=root/"scorer"/r
        d.mkdir(mode=0o700)
        truth={"target":deck.target,"literal":printed_equality(deck.wire),"components":deck.components,
               "ordinals":deck.ordinals}
        write_array(root/"reader"/f"{r}.npy",deck.wire)
        for k,v in truth.items():
            write_array(d/f"{k}.npy",v)
        receipt[r]={"base_contexts":len(deck),"rows":len(deck)*16,"B64":deck.batches,
                    "wire_sha256":array_pin(deck.wire),"truth_sha256":{k:array_pin(v) for k,v in truth.items()}}
    result={**bindings,"status":"E394_exact_generated_source_admitted","phase":phase,"roles":receipt,
            "within_phase_intersections":crossings,"previous_intersections":previous,
            "prior_source_counts":{k:len(v) for k,v in prior.items()},
            "all_pair_roles_disjoint_using_rounds_0_through_6":True,
            "E301_E322_old_held_or_E377_final_read_or_recreated":False,
            "reader_and_scorer_physically_separate":True,
            "literal_and_dictionary_oracles_exact":True,
            "dictionary_defeats_literal_equality_every_row":phase=="held"}
    write_json(root/"source.safe.json",result)
    return result


def reader(root,receipt,role):
    shape=(SIZE[role],*LAYOUT,WIDTH)
    a=private_array(root/"reader"/f"{role}.npy",receipt["roles"][role]["wire_sha256"])
    require(a.shape==shape and a.dtype==np.uint8,"E394_blind_reader_array")
    return a


def truth(root,receipt,role):
    r=receipt["roles"][role]
    d=root/"scorer"/role
    items={k:private_array(d/f"{k}.npy",p) for k,p in r["truth_sha256"].items()}
    n=SIZE[role]
    require(set(items)=={"target","literal","components","ordinals"}
            and items["target"].shape==items["literal"].shape==(n,*LAYOUT)
            and items["target"].dtype==items["literal"].dtype==np.uint8
            and all(np.isin(items[k],BITS).all() for k in ("target","literal"))
            and all(np.array_equal(a,b) for a,b in zip((items["components"],items["ordinals"]),exact_groups(n),strict=True)),
            "E394_exact_label_scored_layout_scope")
    return items
