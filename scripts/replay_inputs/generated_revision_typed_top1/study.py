#!/usr/bin/env python3
"""Independent generated identity verification, calibrated abstention, and exact latest routing."""

import argparse
from collections import Counter
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import platform
from statistics import median
from time import perf_counter_ns

import numpy as np
import torch
from torch.nn import functional as F

PROTOCOL='kam-generated-typed-top1-validation-v1'
PRIOR_PIN='d184b8d695feb48955fe4a8794d55837be4b96dca5181b6df1f5cc035678eaba'
PACKAGE=Path('scripts/replay_inputs/generated_revision_latest_event/study.py')
PRIOR_REG=Path('results/general_benchmarks_evidence_loss/ld-generated-revision-latest-event-manifest.json')
FIT=(200051,200057,200069)
SPLITS={'train':(2_001_010,64,False),'calibration_id':(2_002_010,16,False),'calibration_near':(2_003_010,24,True),
        'test_id':(2_004_010,32,False),'test_near':(2_005_010,48,True)}
ARMS=('unconstrained','calibrated_margin','verified_top1','verified_latest_scan','exact_exhaustive')
NULL=36
TOMBSTONE=1<<15
OLDER=3
NEWER=28


def canon(data):
    return (json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()


def hash_bytes(data):
    return sha256(data).hexdigest()


def digest(path):
    return hash_bytes(path.read_bytes())


def read(path):
    return json.loads(path.read_bytes())


def write(path,data):
    tmp=path.with_suffix('.pending');tmp.write_bytes(canon(data));tmp.replace(path)


def load_prior(repo):
    reg=repo/PRIOR_REG; source=repo/PACKAGE
    assert digest(reg)==PRIOR_PIN
    authored=read(reg); assert digest(source)==authored['study_source_sha256']
    visible=importlib.util.spec_from_file_location('typed_top1_reference',source)
    old=importlib.util.module_from_spec(visible);visible.loader.exec_module(old)
    return old,authored


def timing_order():
    base=(0,1,4,2,3)
    a=[[ARMS[(i+k)%len(ARMS)] for i in base] for k in range(len(ARMS))]
    combined=[*a,*(v[::-1] for v in a)]
    assert all(n==2 for n in Counter((x,y) for block in combined for x,y in zip(block,block[1:])).values())
    assert len({(x,y) for block in combined for x,y in zip(block,block[1:])})==20
    return combined


def register(old,prior):
    disjoint={v['key'] for p in prior['data_splits'].values() for v in p['episodes']}
    seeds={v['seed'] for p in prior['data_splits'].values() for v in p['episodes']}
    rows={}
    for name,(first,n,near) in SPLITS.items():
        here=[]
        for seed in range(first,first+n):
            key=old.query_key(seed); as_hex=key.to_bytes(5,'little').hex()
            assert key>=256 and as_hex not in disjoint and seed not in seeds
            here.append({'seed':seed,'key':as_hex});disjoint.add(as_hex);seeds.add(seed)
        rows[name]={'episodes':here,'count':n,'near':near,'ordered_ids_sha256':hash_bytes(canon(here))}
    return {'protocol':PROTOCOL,'source_sha256':digest(Path(__file__)),'predecessor_manifest_sha256':PRIOR_PIN,
        'generator_sha256':prior['study_source_sha256'],'panels':rows,'comparators':list(ARMS),'fit_seeds':list(FIT),
        'learned_proposal':'One unrestricted affine mismatch/recency/null scorer per seed. Train only on the fit panel, 256 AdamW 0.03 updates, 40 matched views per update; no endpoint tuning.',
        'calibration':{'scope':'Separate 16 ID and 24 near-decoy keys, no refit of proposal weights.',
            'threshold_rule':'finite FP32 candidate thresholds formed by 0 and nextafter(each nonnegative observed-vs-null margin, +infinity). Higher threshold only abstains.',
            'demo_objective':'Preserve known latest-slot accuracy within 0.02 absolute of the uncalibrated proposer across both calibration splits. Then maximize exact null on near-decoy never-observed cases, prefer less known loss, then smaller threshold.',
            'known_definition':'Observed keys include latest tombstones. Never-observed queries require true null even if a wrong record is a tombstone.'},
        'verification':{'verified_top1':'Exact five-byte identity comparison of only the learned top-one outcome; return deterministic null on mismatch, do not search.',
            'verified_latest_scan':'If top-one passes exact identity, compare the later eligible slots and prefer their latest exact match if present; otherwise use the verified slot. If top-one fails, compare all slots. Eager vectorized masks still compare the full key tensor; any suffix count is logical work, not measured allocation.',
            'exact_exhaustive':'Direct vectorized latest exact-key scan over serialized bytes, without a learned proposal.',
            'copy':'All arms use the same byte copy. A selected tombstone emits absence while retaining a distinct exact non-null route.',
            'negative_fixture':'Before training, force the initial matching slot for old-active/latest-deleted, and old-deleted/latest-active records. Identity must pass for both stale records while full latest recovery and exhaustive agree.'},
        'budget':{'retained_bytes':320,'observed_event_bytes':7,'persistent_append_cursor_included':1,'attempted_bytes_per_event':8,
            'scope':'Exact typed query identity only, unique bytes are authoritative. No semantic or ambiguous aliases.'},
        'gate':{'primary':'OOD never-observed false emitted presence reduction of top-one exact verification versus unrestricted baseline.',
            'minimum_point_reduction':.25,'min_two_seed_reduction':2,'paired_interval_lower_above':.10,'known_exact_latest_nondegradation':.02,
            'bootstrap':'20,000 paired resamples of fits and entire cases; PCG64 seed 200091. Canonical integer joint-delta histogram for reproducibility.'},
        'metrics':['known latest-slot and payload accuracy','exact tombstone route and tombstone absence','restored/repeated exact latest and payload',
                   'known active abstention and dropped correct latest slots','near-decoy never-observed exact null and false presence',
                   'stale exact matching routes','full-fidelity route and copied byte parity with exhaustive'],
        'timing':{'orders':timing_order(),'batch':'First eight calibration-ID episodes, 40 rows; prepacked counted state. Includes key feature extraction, learned proposal where used, identity/latest checks, and same copy.',
                  'warmup_each_arm':16,'timed_calls_per_block':64,'blocks_each_arm':10,'single_cpu_thread':True},
        'seals':'Train constructs only fit episodes. Authenticate 3 fitted checkpoint hashes before building calibration. Authenticate those and the complete deterministic calibration receipt before constructing either final split.',
        'runtime':{'python':platform.python_version(),'system':platform.system(),'machine':platform.machine(),
            'numpy':np.__version__,'torch':str(torch.__version__),'threads':1}}


def materialize(old,lock,split,access,level):
    allowed={'fit':{'train'},'calibrate':{'calibration_id','calibration_near'},
             'test':{'calibration_id','test_id','test_near'}}
    assert split in allowed[level] and split not in access
    spec=lock['panels'][split]; ids=spec['episodes']
    assert hash_bytes(canon(ids))==spec['ordered_ids_sha256']
    rows=[]
    for m in ids:
        current=old.episode(m['seed'],spec['near']);assert all(v[1].hex()==m['key'] for v in current)
        rows.extend(current)
    state=torch.tensor([list(r[0]) for r in rows],dtype=torch.uint8)
    query=torch.tensor([list(r[1]) for r in rows],dtype=torch.uint8)
    gold=torch.tensor([r[2] for r in rows]);has=torch.tensor([r[3][0] for r in rows]);word=torch.tensor([r[3][1] for r in rows])
    assert state.shape==(spec['count']*5,320) and bool((state[:,0]==36).all())
    typed=old.key_oracle(state,query); existed,payload=old.direct_copy(state,typed)
    assert torch.equal(typed,gold) and torch.equal(existed,has) and torch.equal(payload,word)
    data=(state,query,gold,has,word)
    access[split]=spec['count']
    return data,hash_bytes(b''.join(t.numpy().tobytes() for t in data)),max(r[4] for r in rows)


def top1_is_exact(old,state,query,candidate):
    keys=old.key_records(state)[:,:,:5]; safe=candidate.clamp(max=35)
    return (candidate<state[:,0])&(keys[torch.arange(len(state)),safe]==query).all(dim=1)


def top1_validate(old,state,query,candidate):
    return torch.where(top1_is_exact(old,state,query,candidate),candidate,NULL)


def latest_after_check(old,state,query,candidate):
    verified=top1_is_exact(old,state,query,candidate)
    start=torch.where(verified,candidate,-1)
    times=torch.arange(36)[None,:]
    eligible=(times<state[:,0,None]) & (times>start[:,None])
    key_match=(old.key_records(state)[:,:,:5]==query[:,None,:]).all(-1)
    after=torch.where(eligible & key_match,times,-1).max(dim=1).values
    return torch.where(after>=0,after,torch.where(verified,candidate,NULL))


def prefit_fixture(old,work):
    key=0x104234f172
    states=[]
    # Keep the physical shape identical to experiment rows while deliberately forcing a stale matching proposal.
    for first_deleted,last_deleted in ((False,True),(True,False)):
        snapshot=bytearray(320)
        for i in range(36):
            token=old.record(key,132 if i==OLDER else 617,first_deleted if i==OLDER else last_deleted) if i in (OLDER,NEWER) else old.record(0x1042300000+i,i+77,False)
            snapshot[1+7*i:1+7*(i+1)]=token;snapshot[0]+=1
        states.append(list(snapshot))
    state=torch.tensor(states,dtype=torch.uint8); q=torch.tensor([list(key.to_bytes(5,'little'))]*2,dtype=torch.uint8)
    stale=torch.tensor([OLDER,OLDER]); active=top1_validate(old,state,q,stale);latest=latest_after_check(old,state,q,stale)
    assert active.tolist()==[OLDER,OLDER] and latest.tolist()==[NEWER,NEWER]
    base_has,base_word=old.direct_copy(state,active); true_has,correct_word=old.direct_copy(state,latest)
    assert base_has.tolist()==[True,False] and true_has.tolist()==[False,True]
    assert base_word.tolist()==[132,0] and correct_word.tolist()==[0,617]
    assert torch.equal(latest,old.key_oracle(state,q))
    wrong=top1_validate(old,state,q,torch.tensor([4,14]));assert wrong.tolist()==[NULL,NULL]
    write(work/'prefit-stale-fixture.json',{'protocol':PROTOCOL+'-positive-negative-fixture','manifest_sha256':digest(work/'manifest.json'),
          'source':'Two constructed examples, unrelated to fit or endpoint keys.',
          'forced_stale_matching_records_accepted_by_identity_guard':2,'latest_control_recovers_both_reference_slots':True,
          'identity_guard_wrong_presence_after_tombstone_and_restore':True,'wrong_key_proposals_emitted_null':2})


def fit(old,work,lock):
    assert not list(work.glob('*.pt')) and not (work/'fit-seal.json').exists()
    visits={}; data,stamp,dirty=materialize(old,lock,'train',visits,'fit'); assert dirty<=8
    inputs,visibility=old.features(data[0],data[1]); target=data[2]
    receipts={}
    for seed in FIT:
        torch.manual_seed(seed);net=old.Scorer('unconstrained'); opt=torch.optim.AdamW(net.parameters(),lr=.03)
        plan,schedule=old.schedule(seed)
        for row in plan:
            opt.zero_grad(set_to_none=True); loss=F.cross_entropy(net(inputs[row],visibility[row]),target[row]);assert torch.isfinite(loss)
            loss.backward(); opt.step()
        output=work/f'{seed}.pt'; tmp=output.with_suffix('.pending')
        torch.save({'model':net.state_dict(),'seed':seed,'steps':256},tmp);tmp.replace(output)
        receipts[str(seed)]={'checkpoint_sha256':digest(output),'draw_sha256':schedule,
                            'fit_panel_sha256':stamp,'updates':256,'row_exposure':10240,'parameter_count':sum(p.numel() for p in net.parameters())}
    assert len(receipts)==3 and visits=={'train':64}
    write(work/'fit-seal.json',{'protocol':PROTOCOL+'-fit','manifest_sha256':digest(work/'manifest.json'),
                              'prefit_fixture_sha256':digest(work/'prefit-stale-fixture.json'),'access':visits,'by_seed':receipts})


def authenticate_fit(old,work):
    raw=read(work/'fit-seal.json')
    assert raw['manifest_sha256']==digest(work/'manifest.json') and raw['access']=={'train':64}
    assert raw['prefit_fixture_sha256']==digest(work/'prefit-stale-fixture.json')
    assert list(map(int,raw['by_seed']))==sorted(FIT)
    for seed in FIT:
        row=raw['by_seed'][str(seed)]
        assert (row['updates'],row['row_exposure'],row['parameter_count'])==(256,10240,44)
        assert row['draw_sha256']==old.schedule(seed)[1] and row['checkpoint_sha256']==digest(work/f'{seed}.pt')
    return raw


def model(old,work,seed):
    saved=torch.load(work/f'{seed}.pt',map_location='cpu',weights_only=True); assert (saved['seed'],saved['steps'])==(seed,256)
    ready=old.Scorer('unconstrained');ready.load_state_dict(saved['model']);return ready.eval()


def proposal(old,net,state,query):
    feature,mask=old.features(state,query); logits=net(feature,mask)
    score,top=logits[:,:36].max(dim=1);margin=score-logits[:,36]
    original=logits.argmax(dim=1)
    assert torch.equal(original,torch.where(margin>=0,top,NULL))
    return original,top,margin


@torch.inference_mode()
def calibration(old,work,lock):
    assert not (work/'calibration-seal.json').exists()
    trained=authenticate_fit(old,work); visits={}
    clean,clean_hash,_=materialize(old,lock,'calibration_id',visits,'calibrate')
    near,near_hash,_=materialize(old,lock,'calibration_near',visits,'calibrate')
    assert visits=={'calibration_id':16,'calibration_near':24}
    all_state,all_query,gold,has,words=tuple(torch.cat((c,n),dim=0) for c,n in zip(clean,near,strict=True))
    all_known=gold<NULL; near_unknown=(torch.arange(len(gold))>=len(clean[2])) & ~all_known
    rows={}
    for seed in FIT:
        base,best,margin=proposal(old,model(old,work,seed),all_state,all_query)
        m=margin[margin>=0].unique(sorted=True); infinit=torch.full_like(m,torch.inf)
        available=[0.,*torch.nextafter(m,infinit).tolist()]
        before=int((base[all_known]==gold[all_known]).sum()); n_known=int(all_known.sum())
        fit_candidates=[]
        for threshold in available:
            pos=torch.where(margin>=threshold,best,NULL)
            count=int((pos[all_known]==gold[all_known]).sum()); lost=before-count
            if lost/n_known<=.02:
                fit_candidates.append((int((pos[near_unknown]==NULL).sum()),-lost,-threshold,count))
        assert fit_candidates
        exact,minus_lost,minus_t,known=max(fit_candidates)
        assert known==before+minus_lost
        rows[str(seed)]={'threshold':-minus_t,'candidate_count':len(available),'allowed_candidate_count':len(fit_candidates),
                        'near_never_observed_queries':int(near_unknown.sum()),'baseline_near_exact_null':int((base[near_unknown]==NULL).sum()),
                        'calibrated_near_exact_null':exact,'known_query_with_event_count':n_known,
                        'baseline_known_exact_latest':before,'calibrated_known_exact_latest':known}
    write(work/'calibration-seal.json',{'protocol':PROTOCOL+'-calibration','manifest_sha256':digest(work/'manifest.json'),
              'fit_seal_sha256':digest(work/'fit-seal.json'),'access':visits,'id_sha256':clean_hash,'near_sha256':near_hash,'by_seed':rows})


def prediction(old,mode,net,threshold,state,query,known_proposal=None):
    if mode=='exact_exhaustive':return old.key_oracle(state,query)
    raw,best,margin=proposal(old,net,state,query) if known_proposal is None else known_proposal
    if mode=='unconstrained':return raw
    if mode=='calibrated_margin':return torch.where(margin>=threshold,best,NULL)
    if mode=='verified_top1':return top1_validate(old,state,query,raw)
    if mode=='verified_latest_scan':return latest_after_check(old,state,query,raw)
    raise ValueError(mode)


@torch.inference_mode()
def outcome(old,net,threshold,data):
    state,query,gold,has,value=data; n=len(gold)//5
    models={}; masks={}; shared=proposal(old,net,state,query)
    with_older=(gold<NULL)&(gold>0)
    for mode in ARMS:
        selected=prediction(old,mode,net,threshold,state,query,shared)
        present,word=old.direct_copy(state,selected)
        correct=selected==gold; answer=(present==has)&(~has | (word==value))
        contains=gold<NULL; is_tomb=contains & ~has; not_seen=~contains
        emitted_wrong=present & not_seen
        accept_old=with_older&(selected<gold)&top1_is_exact(old,state,query,selected)
        view={name:{'exact_slot':int(correct.reshape(-1,5)[:,i].sum()),'exact_answer':int(answer.reshape(-1,5)[:,i].sum())}
              for i,name in enumerate(old.VIEWS)}
        models[mode]={'cases':n,'known_episode_rows':int(contains.sum()),'known_exact_latest':int((correct&contains).sum()),
            'known_exact_answer':int((contains&answer).sum()),'never_observed':int(not_seen.sum()),
            'never_observed_exact_null':int((not_seen & (selected==NULL)).sum()),'never_observed_false_presence':int(emitted_wrong.sum()),
            'target_tombstone_rows':int(is_tomb.sum()),'target_tombstone_exact_slot':int((correct & is_tomb).sum()),
            'target_tombstone_absence':int((~present & is_tomb).sum()),'stale_matching_routes':int(accept_old.sum()),
            'observed_live_rows':int(has.sum()),'observed_live_abstentions':int((has & ~present).sum()),
            'whole_case_answer_exact':int(answer.reshape(-1,5).all(dim=1).sum()),'by_view':view}
        masks[mode]=(selected,correct.reshape(-1,5).numpy(),emitted_wrong[not_seen].numpy())
    assert torch.equal(masks['verified_latest_scan'][0],masks['exact_exhaustive'][0]) and torch.equal(masks['exact_exhaustive'][0],gold)
    # Pure verification accepts the original correct latest slot whenever that slot is non-null.
    assert bool((masks['verified_top1'][0][masks['unconstrained'][0]==gold] == gold[masks['unconstrained'][0]==gold]).all())
    assert models['verified_top1']['never_observed_exact_null']==n
    return models,masks


@torch.inference_mode()
def timing(old,net,threshold,state,query,orders):
    samples={k:[] for k in ARMS}
    def call(tag):
        slot=prediction(old,tag,net,threshold,state,query)
        return old.direct_copy(state,slot)
    for arm in ARMS:
        for i in range(16):call(arm)
    for order in orders:
        for mode in order:
            start=perf_counter_ns()
            for i in range(64):call(mode)
            samples[mode].append((perf_counter_ns()-start)/64000.)
    median_abs={mode:median(cells) for mode,cells in samples.items()}
    overhead={name:median(x-y for x,y in zip(samples[name],samples['unconstrained'],strict=True)) for name in ARMS}
    return {'batch_rows':len(state),'blocks':len(orders),'wall_us_per_batch_blocks':samples,'medians_us':median_abs,
            'paired_median_delta_to_unconstrained_us':overhead,
            'largest_candidate_record_boolean_mask_bytes':len(state)*36,
            'record_identity_comparisons_eager':{'verified_top1_records':len(state),'verified_latest_scan_masked_key_rows':len(state)*36,'exact_exhaustive_key_rows':len(state)*36}}


def score(old,work,lock):
    assert not (work/'endpoint.json').exists()
    fitted=authenticate_fit(old,work); cal=read(work/'calibration-seal.json')
    assert cal['protocol']==PROTOCOL+'-calibration' and cal['manifest_sha256']==digest(work/'manifest.json')
    assert cal['fit_seal_sha256']==digest(work/'fit-seal.json') and cal['access']=={'calibration_id':16,'calibration_near':24}
    assert set(cal['by_seed'])==set(map(str,FIT)) and all(v['baseline_known_exact_latest']-v['calibrated_known_exact_latest']<=.02*v['known_query_with_event_count'] for v in cal['by_seed'].values())
    visits={}; id_,a_hash,id_dirty=materialize(old,lock,'test_id',visits,'test')
    near,b_hash,near_dirty=materialize(old,lock,'test_near',visits,'test')
    benchmark,c_hash,_=materialize(old,lock,'calibration_id',visits,'test');assert c_hash==cal['id_sha256']
    assert len({a_hash,b_hash,c_hash,cal['near_sha256'],fitted['by_seed'][str(FIT[0])]['fit_panel_sha256']})==5
    tables={}; allout=[]; losses=[]
    for seed in FIT:
        net=model(old,work,seed); cutoff=cal['by_seed'][str(seed)]['threshold']
        a,_=outcome(old,net,cutoff,id_);b,masks=outcome(old,net,cutoff,near)
        gain=masks['unconstrained'][2].astype(np.int8)-masks['verified_top1'][2].astype(np.int8);allout.append(gain)
        known=np.sum(masks['unconstrained'][1][:,:4].astype(np.int8)-masks['verified_top1'][1][:,:4].astype(np.int8));losses.append(int(known))
        tables[str(seed)]={'test_id':a,'test_near':b,'calibration_id_timing':timing(old,net,cutoff,benchmark[0][:40],benchmark[1][:40],lock['timing']['orders'])}
    effect=np.stack(allout);assert effect.shape==(3,48)
    hist=sorted(Counter(tuple(map(int,x)) for x in effect.T).items()); packed=np.array([v for v,n in hist for _ in range(n)]).T
    rng=np.random.default_rng(200091); fs=rng.integers(0,3,size=(20000,3)); ep=rng.integers(0,48,size=(20000,48))
    draws=packed[fs[:,:,None],ep[:,None,:]].mean((1,2)); lo,hi=map(float,np.quantile(draws,[.025,.975]))
    point=float(effect.mean()); points=effect.mean(axis=1)
    known_loss=sum(losses)/(48*4*3); gates={'mean_false_presence_reduction_at_least_25pp':point>=.25,
        'positive_two_seeds':bool(np.sum(points>0)>=2),'paired_lower_above_10pp':lo>.10,'known_latest_loss_no_more_than_2pp':known_loss<=.02}
    write(work/'endpoint.json',{'protocol':PROTOCOL+'-endpoint','manifest_sha256':digest(work/'manifest.json'),
        'fit_seal_sha256':digest(work/'fit-seal.json'),'calibration_seal_sha256':digest(work/'calibration-seal.json'),
        'final_access':visits,'endpoint_panel_sha256':{'test_id':a_hash,'test_near':b_hash},'max_dirty_bytes':{'test_id':id_dirty,'test_near':near_dirty},'by_seed':tables,
        'primary':{'false_presence_reduction':point,'paired_95':[lo,hi],'paired_seed_effects':points.tolist(),'known_latest_loss':known_loss,
                   'known_latest_row_loss_by_seed':losses,'paired_delta_histogram':[{'fit_deltas':list(v),'episodes':n} for v,n in hist],
                   'gates':gates,'passes':all(gates.values())}})


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('freeze','fixture','fit','calibrate','score'));p.add_argument('work',type=Path);p.add_argument('--code-root',type=Path,required=True);a=p.parse_args()
    assert __debug__; torch.set_num_threads(1);torch.set_num_interop_threads(1)
    old,prior=load_prior(a.code_root.resolve());lock=register(old,prior)
    if a.phase=='freeze':
        a.work.mkdir(parents=True,exist_ok=False);write(a.work/'manifest.json',lock);return
    assert lock==read(a.work/'manifest.json')
    if a.phase=='fixture':prefit_fixture(old,a.work)
    if a.phase=='fit':fit(old,a.work,lock)
    if a.phase=='calibrate':calibration(old,a.work,lock)
    if a.phase=='score':score(old,a.work,lock)

if __name__=='__main__':main()
