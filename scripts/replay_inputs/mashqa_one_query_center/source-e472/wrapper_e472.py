"""E472 custody stages: owner inventory projection, gold-free fit, tune scales, blind rank."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import hmac
from importlib import import_module
from io import BytesIO
from itertools import combinations
import json
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace
import unicodedata

import numpy as np

ROOT=Path(__file__).resolve().parent
STUDY='kam-mashqa-e472-frozen-inventory-center-v1'
PROTOCOL='31639290493db7ed9efd27953a648647f70ad72126cceb314db35dae119a8025'
E451_STAGE='25e9f262f45721fd2a7e6180bdd3eddcec686e407645723ef0268fca285eb2b8'
E450_STAGE='4015af5045de2eee8d79b2be8f65030baeb723e2aa1dab1aeab5f2141c7095f1'
E450_HANDOFF='667b8f230e404156c07ab741b2664c3709737e951c5025dc2d2585418169c0e8'
E451_SELECTION='23bb72323f23dd84bd5e3e30db035e5e709502185be71c58a2e98393a0dd81a6'
E466_ROLE='unused-train-assessment'
E466_SOURCE='98784d2345cad49cecd415d3362360f305c3dff3de297088f85fa8745fbfefa5'
E466_TOKEN='f058ab15912d5ba448e9dfeea9a056a514a5c5728a746e4d96d1f44e8d439779'
E466_STAGE='8bb7a5b60a2e0c9046b9441da5afd3257913de719ef300e5c8f0261b394515e2'
E466_PROTOCOL='15b5842b015d7ab09f2b01a76da8d388f5d80bb899ee536172a73513ab668933'
E467_CORE='beca0eb7f4c7b4493d96cab755b642eb41c70825bd5c250d7566556adbb026e6'
E467_STAGE='3b57f5e5af82850380b03ec987d8b53410a2b7fe9877ef69af7ca062300963aa'
E437_SOURCE={'handoff_e437.py':'ac37716de5653f8e9be187ebfd05694cc6b64f589390e86dae0bdd77ba099391',
             'e435_source.py':'ec329addee9f8b1be8f6bee135e2f63118e8a12fd709d252e1bfe71be27c6047'}
TRAIN_ROLES=('fit','tuning')
MODEL_SEEDS=(451013,451031,451043,451057,451069)
ARM_NAMES=('stock','global','conditional','donor')
CAP=384*1024**2


def digest(raw):
    return sha256(raw).hexdigest()


def need(ok,where):
    if not ok:
        raise ValueError(where)


def encode(value):
    return (json.dumps(value,ensure_ascii=True,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()


def norm(s):
    return ' '.join(unicodedata.normalize('NFKC',s).casefold().split())


def pin(s):
    return type(s) is str and len(s)==64 and all(c in '0123456789abcdef' for c in s)


def base(a,phase):
    return {'study':STUDY,'phase':phase,'protocol_sha256':PROTOCOL,'stage_sha256':a.stage_sha256,
            'e467_stage_sha256':E467_STAGE,'e450_handoff_sha256':E450_HANDOFF,
            'e451_stage_sha256':E451_STAGE,'e451_selection_sha256':E451_SELECTION}


def bind_sources(folder):
    folder=folder.resolve(strict=True)
    need(digest((folder/'E451_STAGE.sha256').read_bytes())==E451_STAGE,'e472_original_e451_source_manifest')
    for line in (folder/'E451_STAGE.sha256').read_text().splitlines():
        expected,name=line.split(maxsplit=1)
        item=folder/name
        need(item==item.resolve(strict=True) and item.is_relative_to(folder) and digest(item.read_bytes())==expected,
             'e472_original_e451_source_bytes')
    need(digest((ROOT/'center_e467.py').read_bytes())==E467_CORE,'e472_exact_E467_source_core')
    sys.path.insert(0,str(folder))
    engine=import_module('rank_e451')
    need(Path(engine.__file__).resolve()==folder/'rank_e451.py','e472_original_e451_import')
    engine.verify_source(E451_STAGE)
    core=import_module('center_e467')
    need(Path(core.__file__).resolve()==ROOT/'center_e467.py','e472_exact_E467_import')
    need(tuple(engine.SCHEDULE.seeds)==MODEL_SEEDS and engine.SCHEDULE.batch==32 and engine.SCHEDULE.rank==16,
         'e472_exact_checkpoint_and_physical_score_schedule')
    return engine,core


def stage(expected):
    b=(ROOT/'E472_STAGE.sha256').read_bytes()
    need(digest(b)==expected and digest((ROOT/'PROSPECTIVE_E472.md').read_bytes())==PROTOCOL,
         'e472_frozen_wrapper_prospect_and_stage')
    members={}
    for line in b.decode('ascii').splitlines():
        sha,name=line.split(maxsplit=1)
        f=ROOT/name
        need(name not in members and f.is_relative_to(ROOT) and f==f.resolve() and digest(f.read_bytes())==sha,
             'e472_wrapper_source_pins')
        members[name]=sha
    need(set(members)=={'PROSPECTIVE_E472.md','wrapper_e472.py','center_e467.py','fixture_e472.py','README.md','GENERATED.safe.json'},
         'e472_exact_wrapper_source_roster')


def helper_e437(folder):
    folder=folder.resolve(strict=True)
    for name,expected in E437_SOURCE.items():
        need(digest((folder/name).read_bytes())==expected,'e472_exact_E450_token_engine')
    sys.path.insert(0,str(folder))
    module=import_module('handoff_e437')
    need(Path(module.__file__).resolve()==folder/'handoff_e437.py','e472_original_E450_token_engine_import')
    return module


def normalize_paths(opts,names):
    need(type(opts) is dict and set(opts)==set(names),'e472_exact_phase_input_roster')
    result={k:Path(v) for k,v in opts.items()}
    need(all(v.is_absolute() and v.parent==v.parent.resolve() for v in result.values()),'e472_absolute_canonical_input_paths')
    return result


def read_config(a):
    with a.config.open('rb') as f:
        raw=f.read(64*1024+1)
    need(len(raw)<=64*1024,'e472_path_only_config_cap')
    return json.loads(raw)


def map_selection(a,engine,source,*,weights):
    paths=SimpleNamespace(stage_sha256=E451_STAGE,e450_stage_sha256=E450_STAGE,handoff_sha256=E450_HANDOFF)
    return engine.selected(paths,source,a.e451_selection,E451_SELECTION,with_weights=weights)


def shared_source(a,engine,*,weights=False):
    source=engine.handoff(a.e450_handoff,E450_HANDOFF,E450_STAGE)
    previous,states=map_selection(a,engine,source,weights=weights)
    return source,previous,states


def opaque(nonce,domain,value):
    return hmac.digest(nonce,encode([STUDY,domain,value]),'sha256')


def fingerprint_inventory_rows(document_wire, offsets, qref, kref, nonce,role):
    """Compute permitted HMAC and equivalence arrays only after full E450 BPE replay."""
    need(type(document_wire) is dict and set(document_wire)=={'study','role','documents'} and
         document_wire['study']=='kam-mashqa-owner-blind-e450-v1' and document_wire['role']==role,
         'e472_exact_owner_blind_envelope')
    per_query=[]
    normalized=[]
    equiv_pool={}
    seen_docs=set()
    position=0
    for document in document_wire['documents']:
        need(set(document)=={'document','sentences','questions'} and pin(document['document'])
             and document['document'] not in seen_docs and document['sentences'] and document['questions'] and
             all(type(x) is str and x.strip() for x in document['questions']+document['sentences']),
             'e472_original_owner_document_inventory')
        seen_docs.add(document['document'])
        handle=np.frombuffer(opaque(nonce,'ordered-original-inventory-v1',document['sentences']),dtype=np.uint8)
        classes=[equiv_pool.setdefault(norm(v),len(equiv_pool)) for v in document['sentences']]
        for _ in document['questions']:
            lo,hi=offsets[position:position+2]
            need(hi-lo==len(classes),'e472_exact_owner_occurrence_shape')
            per_query.append(handle)
            if role=='tuning':
                normalized.extend(classes)
            position+=1
    need(position==len(qref),'e472_exact_flat_owner_question_order')
    ledger={'inventory_hmac':np.stack(per_query),
            'normalized_candidate_ref':np.asarray(normalized,np.int32),
            'candidate_indptr':offsets.copy()}
    display=summarize_geometry(ledger,role,qref,kref,offsets)
    return ledger,display


def as_handles(a):
    return tuple(row.tobytes().hex() for row in a)


def summarize_geometry(ledger,role,qref,kref,offsets):
    require={'inventory_hmac','normalized_candidate_ref','candidate_indptr'}
    need(set(ledger)==require and role in TRAIN_ROLES,'e472_numeric_inventory_ledger_fields')
    handle,source_equiv,ptr=(ledger[k] for k in ('inventory_hmac','normalized_candidate_ref','candidate_indptr'))
    need(handle.dtype==np.uint8 and handle.shape==(len(qref),32) and source_equiv.dtype==np.int32 and
         source_equiv.shape==((len(kref),) if role=='tuning' else (0,)) and
         ptr.dtype==np.int64 and np.array_equal(ptr,offsets),'e472_numeric_inventory_ledger_coordinate_schema')
    keys={}
    identities=as_handles(handle)
    for i,d in enumerate(identities):
        a,b=offsets[i:i+2]
        current=kref[a:b]
        eq=source_equiv[a:b] if role=='tuning' else None
        first,other,questions=keys.setdefault(d,(current,eq,set()))
        need(np.array_equal(first,current) and np.array_equal(other,eq),'e472_repeated_inventory_coordinate_collision')
        questions.add(int(qref[i]))
    # Counts use distinct E419 token carriers, not multiple observed endpoints alone.
    return {'source_rows':len(qref),'source_candidate_occurrences':len(kref),'inventories':len(keys),
            'inventories_with_two_distinct_carriers':sum(len(v[-1])>=2 for v in keys.values()),
            'normalized_equivalence_ledger_emitted':role=='tuning'}


def npz_load(raw,fields):
    with np.load(BytesIO(raw),allow_pickle=False) as b:
        need(len(b.files)==len(fields) and set(b.files)==set(fields),'e472_exact_npz_fields')
        return {k:b[k] for k in fields}


def token_meta(engine,role,folder,source,previous):
    c=import_module('custody_e451')
    want=previous['fit_and_tuning_artifacts'][role]
    received=c.tokens(role,folder,want['token_receipt_sha256'],source,E450_HANDOFF)
    need(received['tokens_sha256']==want['tokens_sha256'] and received['blind_input_sha256']==want['blind_input_sha256']
         and received['questions']==source['roles'][role]['questions'],'e472_exact_E451_training_token_junction')
    return received,c.token_arrays(role,folder,received,source,E450_HANDOFF)


def train_numeric(engine,role,opts,source,previous):
    c=import_module('custody_e451')
    opts=normalize_paths(opts,('tokens','features'))
    meta,(scope,(qref,kref,kinds,offsets,nq,nk))=token_meta(engine,role,opts['tokens'],source,previous)
    old=previous['fit_and_tuning_artifacts'][role]
    c.ensure_dir(opts['features'],c.custody0.FEATURE_ROSTER)
    f=c.safe(opts['features']/'encoding.safe.json',old['encoding_receipt_sha256'])
    need(f['study']=='kam-finqa-frozen-e5-encoded-e419-v2' and f['role']==role and
         f['source_receipt_sha256']==old['token_receipt_sha256'] and f['input_token_sha256']==old['tokens_sha256'] and
         f['features_sha256']==old['features_sha256'] and f['encoder_revision']==meta['encoder_revision'] and
         f['dtype']=='FP32' and f['dimension']==384 and f['native_ranked_or_any_labels_opened'] is False and
         f['canary']['same_shape_repeat_exact'] is True and f['canary']['duplicate_exact'] is True and
         f['query']['logical_sequences']==nq and f['passage']['logical_sequences']==nk,
         'e472_exact_original_E451_frozen_train_features')
    query,keys=c.features0.feature_arrays(engine.io.read_bytes(opts['features']/'features.private.npz',old['features_sha256'],CAP),384,nq,nk)
    pins={key:old[key] for key in ('source_safe_sha256','token_receipt_sha256','tokens_sha256','encoding_receipt_sha256','features_sha256')}
    need(pins['source_safe_sha256']==E450_HANDOFF,'e472_exact_original_E451_role_identity')
    return c.features0.Corpus(scope,query,keys,qref,kref,kinds,offsets,None,None,pins)


def provision(a,engine):
    source,previous,_=shared_source(a,engine)
    c=import_module('custody_e451')
    cfg=read_config(a)
    need(set(cfg)==set(TRAIN_ROLES),'e472_provision_train_roles_only')
    helper=helper_e437(a.e437_source)
    t=helper.tokenizer(a.tokenizer)
    nonce=engine.io.read_bytes(a.owner_nonce,source['owner_nonce_sha256'],32)
    need(len(nonce)==32,'e472_exact_owner_nonce_bytes')
    analyses={}; products={}; inventory_sets={}
    for role in TRAIN_ROLES:
        opts=normalize_paths(cfg[role],('blind','tokens'))
        shape=source['roles'][role]
        meta,(_, (qref,kref,kinds,offsets,_,_))=token_meta(engine,role,opts['tokens'],source,previous)
        original=c.io.stable_json(engine.io.read_bytes(opts['blind'],shape['blind_sha256'],64*1024**2))
        replay,_=helper.token_arrays(t,{**original,'study':helper.STUDY},role,shape)
        signed=npz_load(engine.io.read_bytes(opts['tokens']/'tokens.private.npz',meta['tokens_sha256'],CAP),set(replay))
        need(all(replay[k].dtype==signed[k].dtype and np.array_equal(replay[k],signed[k]) for k in replay),
             'e472_full_pin_E450_BLIND_to_E419_token_replay')
        ledger,diagnostic=fingerprint_inventory_rows(original,offsets,qref,kref,nonce,role)
        inventory_sets[role]=set(as_handles(ledger['inventory_hmac']))
        numeric=engine.rank0.numeric_archive(ledger)
        products[f'{role}-inventory.private.npz']=numeric
        analyses[role]={**diagnostic,'blind_input_sha256':shape['blind_sha256'],
             'token_receipt_sha256':previous['fit_and_tuning_artifacts'][role]['token_receipt_sha256'],
             'tokens_sha256':meta['tokens_sha256'],'inventory_ledger_sha256':digest(numeric)}
    need(inventory_sets['fit'].isdisjoint(inventory_sets['tuning']) and
         analyses['fit']['inventories_with_two_distinct_carriers']>=400 and
         analyses['tuning']['inventories_with_two_distinct_carriers']>=100,'e472_distinct_query_inventory_floor_or_cross_role')
    report={**base(a,'provision'),'role_products':analyses,'input_text_outside_numeric_bundle':True,
        'fit_tune_exact_inventory_disjoint':True,'full_E419_numeric_geometry_replayed':True,
        'model_or_any_gold_opened':False,'held_anything_opened':False}
    return write(engine,a.output,products,'provision.safe.json',report)


def write(engine,output,products,receipt_name,report):
    engine.io.fresh_owner(output)
    for name,raw in products.items():
        engine.io.write_new(output/name,raw)
    return engine.io.write_new(output/receipt_name,engine.io.encode(report))


def authentic(engine,folder,phase,digest_hex,a,roster):
    c=import_module('custody_e451')
    c.ensure_dir(folder,{f'{phase}.safe.json',*roster})
    receipt=c.safe(folder/f'{phase}.safe.json',digest_hex)
    need(all(receipt.get(k)==v for k,v in base(a,phase).items()),'e472_previous_phase_source_binding')
    return receipt


def recover_provision(engine,a):
    got=authentic(engine,a.provision,'provision',a.provision_sha256,a,tuple(f'{r}-inventory.private.npz' for r in TRAIN_ROLES))
    need(got['model_or_any_gold_opened'] is got['held_anything_opened'] is False and
         got['fit_tune_exact_inventory_disjoint'] and got['full_E419_numeric_geometry_replayed'] and
         set(got['role_products'])==set(TRAIN_ROLES),'e472_exact_label_free_inventory_ledger_proof')
    return got


def role_ledger(engine,a,prov,panel):
    role=panel.scope.role
    p=prov['role_products'][role]
    need(p['tokens_sha256']==panel.pins['tokens_sha256'] and p['token_receipt_sha256']==panel.pins['token_receipt_sha256'] and
         p['blind_input_sha256']==panel.scope.wire,'e472_numeric_inventory_role_alignment')
    raw=engine.io.read_bytes(a.provision/f'{role}-inventory.private.npz',p['inventory_ledger_sha256'],CAP)
    ledger=npz_load(raw,{'inventory_hmac','normalized_candidate_ref','candidate_indptr'})
    reconstructed=summarize_geometry(ledger,role,panel.qref,panel.kref,panel.offsets)
    need(all(p.get(k)==v for k,v in reconstructed.items()),'e472_projection_source_census_changed')
    return ledger,reconstructed


def fit(a,engine,core):
    source,old,_=shared_source(a,engine)
    prov=recover_provision(engine,a)
    cfg=read_config(a)
    need(set(cfg)==set(TRAIN_ROLES),'e472_fit_train_roles_only')
    inventories={}
    counters={}
    bindings={}
    for role in TRAIN_ROLES:
        panel=train_numeric(engine,role,cfg[role],source,old)
        ledger,counts=role_ledger(engine,a,prov,panel)
        inventories[role]=core.collect_inventory_means(role=role,handles=as_handles(ledger['inventory_hmac']),
            query_vectors=panel.query_vectors,key_vectors=panel.key_vectors,qref=panel.qref,kref=panel.kref,offsets=panel.offsets)
        counters[role]=counts
        bindings[role]=panel.pins
    need(counters['fit']['inventories_with_two_distinct_carriers']>=400 and
         counters['tuning']['inventories_with_two_distinct_carriers']>=100,'e472_exact_distinct_carrier_floor')
    center,fit_note=core.fit_centers(inventories['fit'],inventories['tuning'])
    states={f'{arm}_{prop}':getattr(value,prop) for arm,value in center.items()
            for prop in ('origin','intercept','coefficient')}
    wire=engine.rank0.numeric_archive(states)
    return write(engine,a.output,{'center.private.npz':wire},'fit.safe.json',{
        **base(a,'fit'),'provision_sha256':a.provision_sha256,'center_data_sha256':digest(wire),
        'ordered_role_geometry':counters,'original_input_bindings':bindings,'estimator_notes':fit_note,
        'fit_tune_support_gold_opened':False,'frozen_ranking_weights_or_scores_opened':False,'assessment_opened':False})


def recover_estimators(engine,core,a):
    fit_receipt=authentic(engine,a.fit,'fit',a.fit_sha256,a,('center.private.npz',))
    need(fit_receipt['assessment_opened'] is fit_receipt['fit_tune_support_gold_opened'] is
         fit_receipt['frozen_ranking_weights_or_scores_opened'] is False and
         fit_receipt['estimator_notes']['fit_uses_support_labels'] is False,
         'e472_original_gold_free_fit_receipt')
    props=('origin','intercept','coefficient')
    wire=engine.io.read_bytes(a.fit/'center.private.npz',fit_receipt['center_data_sha256'],CAP)
    columns=npz_load(wire,{f'{arm}_{prop}' for arm in core.ARM_NAMES for prop in props})
    estimates={}
    for arm in core.ARM_NAMES:
        args=[]
        for name in props:
            numeric=columns[f'{arm}_{name}']
            need(numeric.dtype==np.float64 and numeric.shape==((384,384) if name=='coefficient' else (384,)) and
                 np.isfinite(numeric).all(),'e472_frozen_estimator_weight_shapes')
            args.append(core.readonly(numeric))
        center=core.Center(arm,*args)
        need(core.center_fingerprint(center)==fit_receipt['estimator_notes']['sealed_estimator_payload_checksums'][arm],
             'e472_exact_fitted_center_identity')
        estimates[arm]=center
    return fit_receipt,estimates


def choose_tuning_twins(qref,offsets,ledger,groups,supports):
    """One source-faithful strict twin per original E450 tune component, using no score values."""
    n=len(qref)
    need(len(groups)==len(supports)==n and len(offsets)==n+1,'e472_tuning_support_dimensions')
    ids=as_handles(ledger['inventory_hmac'])
    normalized=ledger['normalized_candidate_ref']
    gathered=defaultdict(list)
    for i,(group,inventory) in enumerate(zip(groups,ids,strict=True)):
        gathered[group,inventory].append(i)
    winner={}
    examined=0
    eligible=0
    for (group,inventory),rows in gathered.items():
        # Every occurrence shape and equivalence array was already authenticated.
        a,b=offsets[rows[0]:rows[0]+2]
        values=normalized[a:b]
        width=b-a
        if width<6:
            continue
        for first,second in combinations(rows,2):
            examined+=1
            A,B=set(supports[first]),set(supports[second])
            need(all(type(j) is int and 0<=j<width for j in A|B),'e472_tuning_candidate_support_domain')
            if qref[first]==qref[second] or not A-B or not B-A or max(len(A),len(B))<2 or width-len(A|B)<2:
                continue
            if {int(values[k]) for k in A-B}&{int(values[k]) for k in B-A}:
                continue
            eligible+=1
            h=digest(encode([STUDY,'tuning-strict-ordered-inventory-v1',inventory,first,second]))
            key=(h,first,second)
            if group not in winner or key<winner[group]:
                winner[group]=key
    twins=tuple((x,y) for _,x,y in sorted(winner.values()))
    need(len(twins)==len({groups[a] for a,b in twins}) and all(groups[a]==groups[b] and ids[a]==ids[b] for a,b in twins),
         'e472_tuning_component_and_exact_inventory_disjoint_pairing')
    return twins,{'within_inventory_pairs_examined':examined,'structural_tuning_pairs':eligible,
                  'tuning_component_count_selected':len(twins),'opaque_tuning_schedule_sha256':digest(encode(twins))}


def runtime_device(a,prior):
    import torch
    need(prior['device_type']==a.device,'e472_same_original_E451_device_type')
    if a.device=='cuda':
        need(torch.cuda.is_available() and torch.cuda.device_count()==1,'e472_one_visible_authorized_GPU')
    return torch.device(a.device)


def tune(a,engine,core):
    source,old,weights=shared_source(a,engine,weights=True)
    prov=recover_provision(engine,a)
    ff,estimators=recover_estimators(engine,core,a)
    need(ff['provision_sha256']==a.provision_sha256,'e472_fit_tune_same_provision_seal')
    cfg=read_config(a)
    need(set(cfg)=={'tuning','tuning_labels'},'e472_calibration_uses_exact_train_derived_tune_inputs_only')
    panel=train_numeric(engine,'tuning',cfg['tuning'],source,old)
    need(panel.pins==ff['original_input_bindings']['tuning'],'e472_fitted_tuner_input_binding')
    c=import_module('custody_e451')
    label_dir=normalize_paths({'tuning_labels':cfg['tuning_labels']},('tuning_labels',))['tuning_labels']
    groups,supports,label_sha=c.owner_labels('tuning',label_dir,source['roles']['tuning'],source['support_pins']['tuning'],panel.offsets)
    ledger,shape=role_ledger(engine,a,prov,panel)
    pairs,geometry=choose_tuning_twins(panel.qref,panel.offsets,ledger,groups,supports)
    device=runtime_device(a,old)
    engine.model0.torch_policy()
    numbers=[]
    fields={arm:[] for arm in core.ARM_NAMES}
    e451_panel=engine.model0.Panel(panel,device)
    for seed in MODEL_SEEDS:
        ranker=engine.model0.Ranker(engine.model0.TRUE,seed,engine.SCHEDULE,device,weights['true',seed]).eval()
        scores=engine.model0.score_panel(ranker,e451_panel,engine.SCHEDULE.batch)
        numbers.append(scores)
        if pairs:
            new=core.score_inventory_fields(ranker=ranker,estimators=estimators,key_vectors=panel.key_vectors,
                candidate_reference=panel.kref,kinds=panel.kinds,offsets=panel.offsets)
        else:
            new={name:np.zeros_like(scores) for name in core.ARM_NAMES}
        for arm in core.ARM_NAMES:
            fields[arm].append(new[arm])
    old_scores=np.stack(numbers)
    fields={name:np.stack(values) for name,values in fields.items()}
    decision=core.choose_scales(role='tuning',stock_scores=old_scores,bias_scores=fields,
                                offsets=panel.offsets,supports=supports,tune_twins=pairs)
    chosen={name:decision['arms'][name]['alpha'] for name in core.ARM_NAMES}
    out={**base(a,'calibration'),'fit_sha256':a.fit_sha256,'provision_sha256':a.provision_sha256,
         'original_tuning_input_bindings':panel.pins,'owner_tuning_labels_sha256':label_sha,
         'owner_tuning_label_receipt_sha256':source['support_pins']['tuning']['support_receipt_sha256'],
         'exact_tuning_pair_geometry':geometry,'train_tuning_source_shape':shape,'scale_decision':decision,
         'alpha_by_arm':chosen,'frozen_seeds':MODEL_SEEDS,'device_type':a.device,
         'original_stock_tuning_score_batch':engine.SCHEDULE.batch,'previously_sealed_frozen_scorer':True,
         'assessment_opened':False,'fit_gold_opened':False,'tuning_gold_read_only_for_alpha':True}
    return write(engine,a.output,{},'calibration.safe.json',out)


E470_STUDY='kam-mashqa-e470-unused-train-stock-ranked-v1'
E466_ENCODING='555c9d16a0516501346117c79f00139bd1039d24f7e60e1074c59380360f72f0'
E470_SCOPE={'study','role','rows','candidates','arms','score_data_sha256','protocol_sha256','stage_sha256',
            'source_e466_stage_sha256','e451_stage_sha256','e450_handoff_sha256','selection_sha256',
            'checkpoint_roster_sha256','blind_artifacts','native_gold_opened','pair_metadata_opened','device_type','rank_application_s'}
E470_BLIND={'source_safe_sha256','blind_input_sha256','token_receipt_sha256','tokens_sha256',
            'encoding_receipt_sha256','features_sha256','lexical_receipt_sha256','lexical_scores_sha256'}


def stock_layout(receipt, original, arms, expected_stage, expected_protocol, rows, candidates, device):
    fixed={'study':E470_STUDY,'role':E466_ROLE,'rows':rows,'candidates':candidates,'arms':arms,
           'protocol_sha256':expected_protocol,'stage_sha256':expected_stage,'source_e466_stage_sha256':E466_STAGE,
           'e451_stage_sha256':E451_STAGE,'e450_handoff_sha256':E450_HANDOFF,'selection_sha256':E451_SELECTION,
           'native_gold_opened':False,'pair_metadata_opened':False,'device_type':device}
    need(set(receipt)==E470_SCOPE and all(type(receipt.get(k)) is type(v) and receipt[k]==v for k,v in fixed.items()) and
         type(receipt['rank_application_s']) in (int,float) and np.isfinite(receipt['rank_application_s']) and
         receipt['rank_application_s']>=0 and pin(receipt['score_data_sha256']) and
         receipt['checkpoint_roster_sha256']==original and pin(expected_stage) and pin(expected_protocol),
         'e472_exact_original_E470_stock_scope')
    p=receipt['blind_artifacts']
    need(set(p)==E470_BLIND and all(pin(v) for v in p.values()) and
         p['source_safe_sha256']==E466_SOURCE and p['token_receipt_sha256']==E466_TOKEN and
         p['encoding_receipt_sha256']==E466_ENCODING,'e472_exact_original_E470_token_feature_source')
    return p


def stock_arrays(bundle,arm_count,offsets):
    y,r,p=(bundle[k] for k in ('scores','ranked_ordinals','candidate_indptr'))
    need(y.dtype==np.float64 and r.dtype==np.int32 and y.shape==r.shape==(arm_count,offsets[-1]) and
         np.all(np.isfinite(y)) and p.dtype==np.int64 and np.array_equal(p,offsets),
         'e472_original_E470_numeric_physical_roster')
    for index,raw in enumerate(y):
        for lo,hi in zip(p[:-1],p[1:],strict=True):
            exact=np.argsort(-raw[lo:hi],kind='stable').astype(np.int32)
            need(np.array_equal(r[index,lo:hi],exact),'e472_E470_unmodified_complete_rank_arithmetic')
    return y,r


def assessment_keys(engine,opts,pins):
    c=import_module('custody_e451')
    paths=normalize_paths(opts,('tokens','features','source','stock'))
    c.ensure_dir(paths['tokens'],c.custody0.TOKENS_ROSTER)
    c.ensure_dir(paths['features'],c.custody0.FEATURE_ROSTER)
    source=c.safe(paths['source'],E466_SOURCE)
    need(source['study']=='kam-mashqa-unused-train-assessment-e466-v1' and source['role']==E466_ROLE
         and source['stage_sha256']==E466_STAGE and source['literal_source_role']=='_train'
         and source['e450_handoff_sha256']==E450_HANDOFF and source['explicit_twin_group_in_blind_wire'] is False
         and source['owner_keys_transfer_authorized'] is False,'e472_exact_E466_materialization_boundary')
    shape=source['shape']
    need(shape['documents']==shape['questions']==1544 and shape['candidate_instances']==58904 and
         shape['blind_sha256']==pins['blind_input_sha256'],'e472_exact_E466_shape')
    tok=c.safe(paths['tokens']/'token-receipt.safe.json',E466_TOKEN)
    need(tok['study']==source['study'] and tok['protocol_sha256']==E466_PROTOCOL and tok['role']==E466_ROLE
         and tok['stage_sha256']==E466_STAGE and tok['source_safe_sha256']==E466_SOURCE
         and tok['blind_input_sha256']==shape['blind_sha256'] and tok['tokens_sha256']==pins['tokens_sha256']
         and tok['questions']==1544 and tok['candidate_instances']==58904 and tok['table_rows']==0 and
         tok['gold_or_model_scores_opened'] is False and tok['owner_keys_opened_by_token_process'] is False,
         'e472_exact_E466_blind_token_receipt')
    scope=c.features0.Scope(E466_ROLE,E466_SOURCE,shape['blind_sha256'],1544,None,candidates=58904)
    raw=engine.io.read_bytes(paths['tokens']/'tokens.private.npz',pins['tokens_sha256'],CAP)
    _,kref,kinds,offsets,nq,nk=c.features0.lexical_arrays(raw,tok,scope)
    need(not np.any(kinds) and (int(np.diff(offsets).min()),int(np.diff(offsets).max()))==(6,207),
         'e472_original_full_assessment_occurrence_range')
    f=c.safe(paths['features']/'encoding.safe.json',E466_ENCODING)
    need(f['study']=='kam-finqa-frozen-e5-encoded-e419-v2' and f['role']==E466_ROLE
         and f['source_receipt_sha256']==E466_TOKEN and f['input_token_sha256']==pins['tokens_sha256']
         and f['features_sha256']==pins['features_sha256'] and f['encoder_revision']==c.custody0.E5_REVISION
         and f['native_ranked_or_any_labels_opened'] is False and f['dtype']=='FP32' and f['dimension']==384
         and f['query']['logical_sequences']==nq and f['passage']['logical_sequences']==nk
         and f['canary']['same_shape_repeat_exact'] is True and f['canary']['duplicate_exact'] is True,
         'e472_exact_E466_original_FP32_frozen_features')
    # Authenticate all bytes, then expose only the passage matrix to this stage.
    feature=engine.io.read_bytes(paths['features']/'features.private.npz',pins['features_sha256'],CAP)
    with np.load(BytesIO(feature),allow_pickle=False) as bank:
        need(len(bank.files)==2 and set(bank.files)=={'query','passage'},'e472_E419_feature_archive_roster')
        keys=bank['passage']
    need(keys.dtype==np.float32 and keys.shape==(nk,384) and np.isfinite(keys).all() and
         (abs(np.linalg.norm(keys.astype(np.float64),axis=1)-1.)<2e-6).all(),'e472_assessment_key_bank_exact_feature_type')
    return keys,kref,kinds,offsets,paths['stock']


def correct_assessment(core,engine,weights,device,stock_y,stock_r,estimators,scales,keys,kref,kinds,offsets):
    """Complete blind layout; no per-example supports, grouping or query representation."""
    need(set(scales)==set(core.ARM_NAMES) and all(alpha in core.SCALES for alpha in scales.values()),
         'e472_only_sealed_native_tune_scales')
    full_scores=[None]*(len(ARM_NAMES)*len(MODEL_SEEDS))
    full_ranks=[None]*len(full_scores)
    for lane,seed in enumerate(MODEL_SEEDS):
        stock=stock_y[lane]
        x,r=core.apply_flat_stored_bias(stock,None,0.,offsets)
        need(np.array_equal(x.view(np.uint64),stock.view(np.uint64)) and np.array_equal(r,stock_r[lane]),
             'e472_zero_scale_pinned_E470_score_and_rank_parity')
        full_scores[lane],full_ranks[lane]=x,r
        if any(scales.values()):
            ranker=engine.model0.Ranker(engine.model0.TRUE,seed,engine.SCHEDULE,device,weights['true',seed]).eval()
            fields=core.score_inventory_fields(ranker=ranker,estimators=estimators,key_vectors=keys,
                candidate_reference=kref,kinds=kinds,offsets=offsets)
        else:
            fields={name:None for name in core.ARM_NAMES}
        for arm_idx,name in enumerate(ARM_NAMES[1:],1):
            spot=arm_idx*len(MODEL_SEEDS)+lane
            full_scores[spot],full_ranks[spot]=core.apply_flat_stored_bias(stock,fields[name],scales[name],offsets)
    return np.stack(full_scores),np.stack(full_ranks)


def rank(a,engine,core):
    _,old,weights=shared_source(a,engine,weights=True)
    fit_receipt,estimates=recover_estimators(engine,core,a)
    cal=authentic(engine,a.calibration,'calibration',a.calibration_sha256,a,())
    need(cal['fit_sha256']==a.fit_sha256 and cal['provision_sha256']==fit_receipt['provision_sha256'] and
         cal['assessment_opened'] is cal['fit_gold_opened'] is False and cal['tuning_gold_read_only_for_alpha'] is True
         and cal['device_type']==a.device and tuple(cal['frozen_seeds'])==MODEL_SEEDS and
         cal['owner_tuning_label_receipt_sha256']==old['fit_and_tuning_artifacts']['tuning']['owner_label_receipt_sha256'],
         'e472_calibration_ready_frozen_train_only')
    cfg=read_config(a)
    opts=normalize_paths(cfg,('tokens','features','source','stock'))
    c=import_module('custody_e451')
    c.ensure_dir(opts['stock'],{'rank.safe.json','ranking.private.npz'})
    rr=c.safe(opts['stock']/'rank.safe.json',a.e470_rank_sha256)
    expected=engine.fit0.arms(engine.SCHEDULE)
    checkpoint_hash=digest(engine.io.encode(old['checkpoints']))
    pins=stock_layout(rr,checkpoint_hash,expected,a.e470_stage_sha256,a.e470_protocol_sha256,1544,58904,a.device)
    keys,kref,kinds,offsets,stock_dir=assessment_keys(engine,cfg,pins)
    source_scores=npz_load(engine.io.read_bytes(stock_dir/'ranking.private.npz',rr['score_data_sha256'],CAP),
                            {'scores','ranked_ordinals','candidate_indptr'})
    y,r=stock_arrays(source_scores,len(expected),offsets)
    roster=[expected.index({'arm':'true','seed':seed}) for seed in MODEL_SEEDS]
    need(roster==list(range(3,8)),'e472_original_E451_true_arm_axis')
    device=runtime_device(a,old)
    engine.model0.torch_policy()
    begin=perf_counter()
    scores,ranks=correct_assessment(core,engine,weights,device,y[roster],r[roster],estimates,cal['alpha_by_arm'],keys,kref,kinds,offsets)
    need(scores.shape==ranks.shape==(20,58904),'e472_final_exact_20_arm_occurrence_shape')
    numeric=engine.rank0.numeric_archive({'scores':scores,'ranked_ordinals':ranks,'candidate_indptr':offsets})
    report={**base(a,'rank'),'fit_sha256':a.fit_sha256,'calibration_sha256':a.calibration_sha256,
        'e470_rank_sha256':a.e470_rank_sha256,'e470_protocol_sha256':a.e470_protocol_sha256,
        'e470_stage_sha256':a.e470_stage_sha256,'e470_score_data_sha256':rr['score_data_sha256'],
        'role':E466_ROLE,'rows':1544,'candidates':58904,'score_data_sha256':digest(numeric),'blind_artifacts':pins,
        'checkpoint_roster_sha256':checkpoint_hash,'arms':[{'arm':arm,'seed':seed} for arm in ARM_NAMES for seed in MODEL_SEEDS],
        'alpha_by_arm':{'stock':0.,**cal['alpha_by_arm']},'alpha_zero_score_and_rank_bitwise_verified':True,
        'native_gold_opened':False,'pair_metadata_opened':False,'query_feature_array_opened_by_correction':False,
        'stock_lexical_hybrid_or_other_frozen_baselines_changed':False,'rank_application_s':perf_counter()-begin,
        'device_type':a.device}
    return write(engine,a.output,{'ranking.private.npz':numeric},'rank.safe.json',report)


def main():
    cli=ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest='phase',required=True)
    for phase in ('provision','fit','calibrate','rank'):
        p=sub.add_parser(phase)
        for flag in ('config','output','e451-source','e450-handoff','e451-selection'):
            p.add_argument('--'+flag,required=True,type=Path)
        p.add_argument('--stage-sha256',required=True)
        if phase=='provision':
            for flag in ('e437-source','tokenizer','owner-nonce'):
                p.add_argument('--'+flag,required=True,type=Path)
        if phase in ('fit','calibrate'):
            p.add_argument('--provision',required=True,type=Path)
            p.add_argument('--provision-sha256',required=True)
        if phase in ('calibrate','rank'):
            p.add_argument('--fit',required=True,type=Path)
            p.add_argument('--fit-sha256',required=True)
            p.add_argument('--device',choices=('cpu','cuda'),required=True)
        if phase=='rank':
            p.add_argument('--calibration',required=True,type=Path)
            for flag in ('calibration-sha256','e470-rank-sha256','e470-stage-sha256','e470-protocol-sha256'):
                p.add_argument('--'+flag,required=True)
    a=cli.parse_args()
    try:
        stage(a.stage_sha256)
        engine,core=bind_sources(a.e451_source)
        fn={'fit':fit,'calibrate':tune,'rank':rank}
        print(provision(a,engine) if a.phase=='provision' else fn[a.phase](a,engine,core))
    except Exception as e:
        where=str(e)
        reason=where if where.startswith('e472_') and where.replace('_','').isalnum() else type(e).__name__
        raise SystemExit(f'E472 {a.phase} source or custody gate stopped ({reason}).') from None


if __name__=='__main__':
    main()
