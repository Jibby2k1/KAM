"""Generated role-graph reserve, opaque assessment and malformed-inventory tests."""
from dataclasses import replace
import json

import project_e461 as p
from fixture_e459 import example


def reject(action):
    try:
        action()
    except ValueError:
        return
    raise AssertionError('invalid fixture was admitted')


def verify():
    rows=[example(i) for i in range(7)]
    native=[doc for doc,text in rows]
    native[6]=replace(native[6],q=()) # Valid inventory without a strict pair.
    rows[6]=native[6],[]
    originals={('train',i):text for i,(_,text) in enumerate(rows)}
    held_a=replace(native[3],role='development',q=())
    held_b=replace(native[4],role='test',q=())
    full=[]
    for doc in native:
        no_truth=tuple(replace(q,gold=None,status='test_gold_sealed',literal=None) for q in doc.q)
        full.append(replace(doc,q=no_truth))
    full += [held_a,held_b]
    # Documents 3 and 4 are connected through dependent original holdout nodes.
    # Documents 2 and 5 stay the same component in both graphs.
    full_components=[[0],[1],[2,5],[3,4,7,8],[6]]
    induced=[[0],[1],[2,5],[3],[4],[6]]
    pure=p.pure_partition(full,full_components,native,induced)
    assert pure==[(0,),(1,),(2,5),(6,)]
    n=b'\x52'*32
    identity=lambda item:p.gate.old.private_id(n,'component',p.gate.component_key(native,item))
    used={'fit':{identity([0])},'tuning':{identity([1])}}
    counts={'fit':1,'tuning':1,'unused-strict':1,'unused-other':1}
    membership,held,geometry=p.held_free_rows(native,pure,originals,n,used,counts)
    assert p.validate_output(membership,held,geometry,counts)==5
    assert geometry['canonical_position_matches']==geometry['any_strict_pair_position_matches']==1
    assert len(held)==1 and held[0]['component']==identity([2,5])
    assert held[0]['candidate_width']==20
    assert 'generated' not in json.dumps((membership,held))
    reject(lambda:p.pure_partition([replace(full[0],sentences=('changed',))]+full[1:],full_components,native,induced))
    reject(lambda:p.pure_partition(full,full_components+[[0]],native,induced))
    reject(lambda:p.pure_partition(full,full_components,native,[[0],[1],[2],[5],[3],[4],[6]]))
    reject(lambda:p.validate_output(membership,[{**held[0],'question':'unexpected field'}],geometry,counts))
    wrong=[{**held[0],'component':identity([0])}]
    reject(lambda:p.validate_output(membership,wrong,geometry,counts))
    print(json.dumps({'study':'kam-e461-generated-role-graph-fixture-v1','original_model_or_native_data_read':False,
        'mixed_components_excluded':True,'returned_only_generated_opaque_train_handles':True,
        'own_train_roles_disjoint':True,'wrong_inventory_partition_control_fail_closed':True,
        'invalid_owner_schema_or_role_fail_closed':True},sort_keys=True))


if __name__=='__main__':
    verify()
