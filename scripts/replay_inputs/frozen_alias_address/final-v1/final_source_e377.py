"""Construction and audit of the separately authorized E377 final carrier."""
import numpy as np

from replay_scope_e377 import (BATCH, BITS, CONTEXTS, SEEDS, domain_roles,
                              placements)
from source_e377 import (Deck, LAYOUT, WIDTH, array_pin, glossary_controls,
                         literal_context, require, role_summary, row_digests,
                         sidecars, verify_views, write_array, write_json)

LITERAL = "final_literal"
GLOSS = ("gloss_original", "gloss_reversed")
ROLES = (LITERAL, *GLOSS)
LENGTHS = {LITERAL:288, **dict.fromkeys(GLOSS,144)}
KEYS = {LITERAL:("target","sham","answer","equal","components","ordinals","plain_equality"),
        **{role:("target","components","ordinals","plain_equality") for role in GLOSS}}


def subset(deck, keep):
    keys = ("wire","target","sham","answer","equal","components","ordinals")
    return Deck(*(np.ascontiguousarray(getattr(deck,k)[keep]) for k in keys))


def independent_plain_equality(wire):
    """The literal control sees fixed slot-header coordinates and the printed query."""
    names = wire[..., np.asarray(BITS)-1]
    match = names == wire[..., 45,None]
    require(np.all(match.sum(axis=-1)==1), "E377F_nonunique_exact_printed_header")
    return np.asarray(BITS,dtype=np.uint8)[match.argmax(axis=-1)]


def exact_groups(deck, count, per_group):
    expected_groups=np.repeat(np.arange(12),per_group)
    expected_ordinals=np.tile(np.arange(per_group),12)
    require(len(deck)==count and deck.wire.shape==(count,*LAYOUT,WIDTH)
            and np.array_equal(deck.components,expected_groups)
            and np.array_equal(deck.ordinals,expected_ordinals)
            and len(row_digests(deck.wire))==count*16,
            "E377F_exact_group_order_or_distinct_rows")


def final_decks(authority):
    """Call only after exact all-20 development and coefficient authentication."""
    require(authority["all_20_development_seals_verified"] is True
            and authority["calibration_gate_passed"] is True
            and authority["permission"]=="materialize_only_registered_E377_final_generated",
            "E377F_release_prerequisite")
    domain=domain_roles()
    phase=LITERAL
    roster=domain[phase]
    count=CONTEXTS[phase]
    require(count==24 and len(roster)==12 and len(set(roster))==12
            and set(roster).isdisjoint((*domain["probe_fit"],*domain["calibration"])),
            "E377F_unregistered_unordered_pair_phase")
    pairs=tuple(placements(count))
    records=[(i, edge, n, a, b) for i,edge in enumerate(roster) for n,(a,b) in enumerate(pairs)]
    generated=[literal_context(edge,SEEDS[phase],i,n,a,b) for i,edge,n,a,b in records]
    data, expected = (np.stack(x) for x in zip(*generated,strict=True))
    literal=sidecars(data,[r[0] for r in records],[r[2] for r in records])
    verify_views(literal)
    require(np.array_equal(literal.target,expected),"E377F_independent_literal_geometry_disagrees")
    exact_groups(literal,LENGTHS[LITERAL],24)
    targets=literal.target[:,0,0,0].reshape(12,24)
    other=literal.target[:,1,0,0].reshape(12,24)
    require(all(tuple(sorted(x))==tuple(sorted(BITS*4)) for x in (*targets,*other)),
            "E377F_physical_address_coverage")
    keep = literal.ordinals < 12
    gloss_input=subset(literal,keep)
    gloss=glossary_controls(gloss_input)
    for deck in gloss:
        exact_groups(deck,144,12)
    out=dict(zip(ROLES,(literal,*gloss),strict=True))
    assess_source(out)
    return out


def assess_source(decks):
    require(set(decks)==set(ROLES),"E377F_expected_literal_and_two_dictionaries")
    literal=decks[LITERAL]
    a,b=(decks[role] for role in GLOSS)
    keep=literal.ordinals<12
    identity=subset(literal,keep)
    require(np.array_equal(independent_plain_equality(literal.wire),literal.target)
            and np.array_equal(a.target,identity.target) and np.array_equal(b.target,identity.target[:,::-1])
            and np.array_equal(a.wire[...,:36],identity.wire[...,:36])
            and np.array_equal(b.wire[...,:36],identity.wire[...,:36])
            and np.array_equal(a.wire[...,44],identity.wire[...,44])
            and np.array_equal(b.wire[...,47],identity.wire[...,47]),
            "E377F_source_target_and_carrier_consistency")
    plain_reference=independent_plain_equality(a.wire)
    require(np.array_equal(plain_reference,independent_plain_equality(b.wire))
            and np.all((plain_reference!=a.target)&(plain_reference!=b.target))
            and np.all(a.target!=b.target),"E377F_glossary_literal_equality_negative")
    return {LITERAL:literal.target, **dict.fromkeys(GLOSS,plain_reference)}


def project_final(output,authority,bindings,dev_root,dev,old_reference):
    decks=final_decks(authority)
    equality=assess_source(decks)
    from development_e377 import source_role
    previous={role:row_digests(source_role(dev_root,dev,role)[0])
              for role in ("probe_fit","calibration")}
    previous.update(old_reference)
    all_rows={role:row_digests(deck.wire) for role,deck in decks.items()}
    references={role:{n:len(s&v) for n,v in previous.items()} for role,s in all_rows.items()}
    cross={f"{k}/{l}":len(all_rows[k]&all_rows[l])
           for i,k in enumerate(ROLES) for l in ROLES[i+1:]}
    require(all(v==0 for value in references.values() for v in value.values())
            and all(v==0 for v in cross.values()),"E377F_registered_exact_source_collision")
    output.mkdir(mode=0o700)
    for child in ("reader","scorer","interventions"):
        (output/child).mkdir(mode=0o700)
    roles={}
    for role,deck in decks.items():
        leaf=output/"scorer"/role
        leaf.mkdir(mode=0o700)
        write_array(output/"reader"/f"{role}.npy",deck.wire)
        table={}
        for key in KEYS[role]:
            selected=equality[role] if key=="plain_equality" else getattr(deck,key)
            table[key]=array_pin(selected)
            write_array(leaf/f"{key}.npy",selected)
            if role==LITERAL and key in ("target","sham"):
                write_array(output/"interventions"/f"{key}.npy",selected)
        summary=role_summary(deck)
        summary["scorer_array_sha256"]=table
        roles[role]=summary
    receipt={"study":"kam-e377-final-source-v1", "status":"exact_registered_final_source_qualified",
             **bindings,"roles":roles,"components":12,"ordinal_order":"component then zero-based ordinal",
             "glossary_ordinals":"registered first 12 of 24 per component",
             "literal_rows":4608,"gloss_rows_per_form":2304,"public_old_rounds_used":[7,8],
             "ordered_fit_calibration_final_pair_sets_disjoint":True,
             "development_source_overlap_and_prior_nonheld_counts":references,
             "pairwise_final_carrier_overlap":cross,"prior_row_set_sizes":{k:len(v) for k,v in previous.items()},
             "symbolic_literal_and_glossary_oracles_exact":True,
             "literal_equality_misses_both_gloss_forms_every_row":True,
             "blind_reader_oracle_actions_and_scorer_physically_separate":True,
             "E301_or_E322_held_opened_or_rebuilt":False}
    require(sum(r["B64"] for r in roles.values())==144,"E377F_final_scope_batch_count")
    write_json(output/"source-final.safe.json",receipt)
    return receipt
