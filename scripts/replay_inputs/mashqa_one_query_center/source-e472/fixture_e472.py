"""Independent generated holdout-free checks for E472 wrapper role and numeric boundaries."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import wrapper_e472 as e


def hashed(s):
    return sha256(s.encode()).hexdigest()


def rejects(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError('unexpected invalid fixture acceptance')


def ready_source(role):
    bank=['authored first','opposite evidence','stable candidate','other','overlap','target','further']
    docs=[{'document':hashed('document'+str(i)),'sentences':bank,'questions':['request '+str(i)]} for i in range(3)]
    return {'study':'kam-mashqa-owner-blind-e450-v1','role':role,'documents':docs}


def geometry():
    ptr=np.arange(0,22,7,dtype=np.int64)
    q=np.asarray([0,0,1],np.int32)
    k=np.tile(np.arange(7,dtype=np.int32),3)
    wire=ready_source('tuning')
    ledger,counts=e.fingerprint_inventory_rows(wire,ptr,q,k,b'p'*32,'tuning')
    assert counts['inventories']==counts['inventories_with_two_distinct_carriers']==1
    assert np.array_equal(ledger['inventory_hmac'][0],ledger['inventory_hmac'][-1])
    assert ledger['normalized_candidate_ref'].tolist()==list(range(7))*3
    pair,tally=e.choose_tuning_twins(q,ptr,ledger,(hashed('a'),hashed('a'),hashed('a')),((0,6),(0,6),(1,6)))
    assert tally['tuning_component_count_selected']==1 and tally['structural_tuning_pairs']==2
    assert (pair[0][0] in (0,1)) and pair[0][1]==2
    bad_bank=[' SAME ','Same','stable candidate','other','overlap','target','further']
    for row in wire['documents']:
        row['sentences']=bad_bank
    bad,tall=e.fingerprint_inventory_rows(wire,ptr,q,k,b'p'*32,'tuning')
    pair,dropped=e.choose_tuning_twins(q,ptr,bad,(hashed('a'),)*3,((0,6),(0,6),(1,6)))
    assert not pair and not dropped['structural_tuning_pairs']
    arr=k.copy(); arr[-1]=1
    rejects(lambda:e.fingerprint_inventory_rows(wire,ptr,q,arr,b'p'*32,'tuning'))
    rejects(lambda:e.fingerprint_inventory_rows(wire,ptr,q,k,b'p'*32,'unused-train-assessment'))
    fit,info=e.fingerprint_inventory_rows(ready_source('fit'),ptr,q,k,b'p'*32,'fit')
    assert info['inventories_with_two_distinct_carriers']==1 and not len(fit['normalized_candidate_ref'])
    assert np.array_equal(fit['inventory_hmac'],ledger['inventory_hmac'])
    repeated,none=e.fingerprint_inventory_rows(ready_source('fit'),ptr,np.zeros(3,np.int32),k,b'p'*32,'fit')
    assert none['inventories_with_two_distinct_carriers']==0
    return {'duplicate_inventories_share_one_equal_weight':True,'distinct_query_carrier_floor_counts':True,
            'same_inventory_requires_exact_key_geometry':True,'strict_tune_excludes_equal_normalized_opponents':True}


def ranking(engine,core):
    seeds=e.MODEL_SEEDS
    arms=engine.fit0.arms(engine.SCHEDULE)
    synthetic_offsets=np.asarray([0,7,14],np.int64)
    row=np.asarray([80.,-20.,0.,-0.,0.,0.,120.,40.,20.,0.,0.,0.,0.,120.],np.float64)
    template=np.stack([row]*18)
    def ranks(array):
        return np.stack([np.concatenate([
            np.argsort(-item[lo:hi],kind='stable') for lo,hi in zip(synthetic_offsets[:-1],synthetic_offsets[1:])])
            for item in array]).astype(np.int32)
    ranker=ranks(template)
    arrays={'scores':template,'ranked_ordinals':ranker,'candidate_indptr':synthetic_offsets}
    checkpoint,stage,protocol=(hashed(w) for w in ('generated checkpoint','generated stage','generated prospect'))
    p={k:hashed(k) for k in e.E470_BLIND}
    p.update(source_safe_sha256=e.E466_SOURCE,token_receipt_sha256=e.E466_TOKEN,encoding_receipt_sha256=e.E466_ENCODING)
    receipt={'study':e.E470_STUDY,'role':e.E466_ROLE,'rows':2,'candidates':14,'arms':arms,
       'score_data_sha256':hashed('no actual stock on disk'),'protocol_sha256':protocol,'stage_sha256':stage,
       'source_e466_stage_sha256':e.E466_STAGE,'e451_stage_sha256':e.E451_STAGE,'e450_handoff_sha256':e.E450_HANDOFF,
       'selection_sha256':e.E451_SELECTION,'checkpoint_roster_sha256':checkpoint,'blind_artifacts':p,
       'native_gold_opened':False,'pair_metadata_opened':False,'device_type':'cpu','rank_application_s':.01}
    assert e.stock_layout(receipt,checkpoint,arms,stage,protocol,2,14,'cpu')==p
    for tamper in ({'native_gold_opened':True},{'pair_metadata_opened':True},{'checkpoint_roster_sha256':hashed('bad')},
                   {'arms':list(reversed(arms))},{'unexpected_labels':1}):
        rejects(lambda:e.stock_layout({**receipt,**tamper},checkpoint,arms,stage,protocol,2,14,'cpu'))
    assert all(np.array_equal(x,y) for x,y in zip(e.stock_arrays(arrays,18,synthetic_offsets),(template,ranker)))
    bad_rank=ranker.copy(); bad_rank[3,0]=1
    rejects(lambda:e.stock_arrays({**arrays,'ranked_ordinals':bad_rank},18,synthetic_offsets))
    assert [arms.index({'arm':'true','seed':s}) for s in seeds]==list(range(3,8))
    # Full logical scores and B1 center use the actual frozen scoring provider with synthetic weights.
    weights={('true',s):engine.model0.model_arrays('true',s,engine.SCHEDULE) for s in seeds}
    x=np.zeros((7,384),np.float32)
    x[0,:2]=[1,1]; x[1,:2]=[0,-1]; x[6,:2]=[2,0]
    center=np.zeros(384,np.float64); center[0]=3
    origin=np.zeros_like(center)
    fit={k:core.Center(k,origin,center,np.zeros((384,384),np.float64)) for k in core.ARM_NAMES}
    values,order=e.correct_assessment(core,engine,weights,'cpu',template[3:8],ranker[3:8],fit,
          {'global':0.,'conditional':.5,'donor':1.},x,np.tile(np.arange(7,dtype=np.int32),2),np.zeros(14,np.uint8),synthetic_offsets)
    assert values.shape==order.shape==(20,14)
    assert np.array_equal(values[:5].view(np.uint64),template[3:8].view(np.uint64))
    assert np.array_equal(values[5:10].view(np.uint64),template[3:8].view(np.uint64))
    assert np.array_equal(order[:5],ranker[3:8])
    assert np.array_equal(order,ranks(values))
    assert values[10,8]>values[10,7] and 6 in order[10,:5] and 6 not in order[15,:5]
    return {'actual_frozen_E451_ranker_generated_only':True,'entire_18_arm_stock_arithmetic_verified':True,
            'rank_output_20_complete_arms':True,'original_true_stock_score_and_rank_bits_exact':True,
            'unregistered_E470_provenance_or_arms_refused':True,'alpha_correction_and_completion_control':True}


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('--e451-source',type=Path,required=True)
    a=p.parse_args()
    engine,core=e.bind_sources(a.e451_source)
    engine.model0.torch_policy()
    result={'study':'kam-e472-generated-custody-and-numeric-fixture-v1','native_or_actual_stock_inputs_opened':False,
            'source_geometry':geometry(),'rank_shape_and_parity':ranking(engine,core)}
    print(json.dumps(result,sort_keys=True,separators=(',',':')))


if __name__=='__main__':
    main()
