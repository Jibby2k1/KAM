"""Strict source, token, feature and owner role bindings for MASH-QA."""
from hashlib import sha256
from importlib import import_module
from io import BytesIO
from pathlib import Path
import sys

import numpy as np


HERE=Path(__file__).resolve().parent
PROTOCOL='fcdaa00762922b75ac5de7560e9064a47028e05247edcf0c2dea2a2df07d9a70'
E450_STAGE='4015af5045de2eee8d79b2be8f65030baeb723e2aa1dab1aeab5f2141c7095f1'
E450_PROTOCOL='85979f655450e5aa6182b9d105a50b5636020fc57283623080d517dfd9a5d09e'
E448_CAPACITY='b61dc2ee121e74aa5108eb8b7700dcdf85b6f721e4a366fa3330ab04f022c246'
E448_GRAPH='7096fce5e6cb7d3c29fc400986915e9627188381b1c960550c9eec72a400bf0c'
E443_ARCHIVE='66c5b829d961a697fad4e2a6ecbb413cf1e2640fbf8b0962ec3ae9f5a55dea72'
E441_STAGE='efb609e4a5fce5ae270e2d31fcd740113fe19f1f3b8d07cd15a5cb73117f262c'
BLIND_STUDY='kam-mashqa-owner-blind-e450-v1'
LABEL_STUDY='kam-mashqa-owner-support-ordinals-e450-v1'
RANK_STUDY='kam-mashqa-e451-residual-ranked-v1'
LEXICAL_STUDY='kam-mashqa-e451-original-sentence-bm25-v1'
TRAIN={'fit':(5000,5600,500),'tuning':(800,1000,100)}
HELD={'official-development':401,'official-test':411}
ROLES=('fit','tuning','official-development','official-test')
CAP=384*1024**2


def need(test,reason):
    if not test:
        raise ValueError(reason)


def digest(data):
    return sha256(data).hexdigest()


def inherited():
    folder=HERE/'e441-verified'
    lock=folder/'E441_STAGE.sha256'
    need(lock.resolve()==lock and digest(lock.read_bytes())==E441_STAGE,'e451-exact-parent-source-manifest')
    for row in lock.read_text().splitlines():
        pin,name=row.split(maxsplit=1)
        path=folder/name
        need(path.resolve()==path and digest(path.read_bytes())==pin,'e451-exact-parent-source-file')
    names=('rank_stage_e441','grade_e441','custody_e441','e424_io','e424_model','e424_features','model_e441','lexical_e441')
    sys.path.insert(0,str(folder))
    try:
        modules=tuple(import_module(n) for n in names)
        need(all(Path(m.__file__).resolve()==folder/(m.__name__+'.py') for m in modules),'e451-deterministic-inherited-import')
    finally:
        sys.path.remove(str(folder))
    modules[0].verify_stage(E441_STAGE)
    return modules


rank0,grade0,custody0,io,model0,features0,fit0,lex0=inherited()
safe=custody0.safe
ensure_dir=custody0.ensure_dir


def handoff(path,wanted,upstream_stage):
    x=safe(path,wanted)
    need(type(x) is dict and x['study']==BLIND_STUDY and x['protocol_sha256']==E450_PROTOCOL
         and upstream_stage==E450_STAGE and x['stage_sha256']==upstream_stage and x['source_capacity_sha256']==E448_CAPACITY
         and x['source_graph_sha256']==E448_GRAPH and x['source_sha256']==E443_ARCHIVE
         and x['canonical_original_article_id_attested'] is False and x['paper_split_performance_claim_admitted'] is False
         and x['literal_val_verification_only'] is True and x['literal_held_roles_reused_in_fit_or_tuning'] is False
         and x['native_rows_or_ids_exported']==x['models_scored']==0
         and all(set(x[k])==set(ROLES) for k in ('roles','support_pins')),'e451-exact-e450-e448-source-boundary')
    for role in ROLES:
        r,p=x['roles'][role],x['support_pins'][role]
        d,q,g,n,t=(r[k] for k in ('documents','questions','components','candidate_instances','twins'))
        at3,at5=r['endpoint_support_fits_at_3'],r['endpoint_support_fits_at_5']
        need(all(type(v) is int for v in (g,d,q,n,t,at3,at5)) and 0<g<=d<=q<=n<=4096*q
             and 0<=at3<=at5<=q and io.pin(r['blind_sha256']) and all(io.pin(v) for v in p.values()),
             'e451-signed-source-role-shape')
        if role in TRAIN:
            low,high,least=TRAIN[role]
            need(low<=q<=high and g>=least and t==0 and set(p)=={'support_receipt_sha256'},
                 'e451-actual-e450-train-cap-floor-shape')
        else:
            size=HELD[role]
            few,many=(r[k] for k in ('union_at_most_5','union_above_5'))
            need(g==d==t==size and q==2*size and type(few) is int and type(many) is int and few>=0 and many>=0
                 and few+many==size and set(p)=={'support_receipt_sha256','held_twin_key_sha256','held_twin_strata_sha256'},
                 'e451-all-pinned-literal-role-twins-with-source-strata')
    return x


def tokens(role,folder,wanted,source,source_pin):
    ensure_dir(folder,custody0.TOKENS_ROSTER)
    tok=safe(folder/'token-receipt.safe.json',wanted)
    r=source['roles'][role]
    need(tok['study']==BLIND_STUDY and tok['protocol_sha256']==E450_PROTOCOL and tok['role']==role
         and tok['source_safe_sha256']==source_pin and tok['source_capacity_sha256']==E448_CAPACITY
         and tok['blind_input_sha256']==r['blind_sha256'] and tok['questions']==r['questions']
         and tok['candidate_instances']==r['candidate_instances'] and tok['table_rows']==0
         and tok['encoder_revision']==custody0.E5_REVISION and tok['tokenizer_sha256']==custody0.E5_TOKENIZER
         and tok['long_input_policy_sha256']==custody0.E5_POLICY and tok['no_truncation'] is True
         and tok['source_archive_opened_by_token_process'] is False and tok['gold_or_model_scores_opened'] is False
         and io.pin(tok['tokens_sha256']),'e451-exact-e450-token-role-and-E419-prefix-policy')
    return tok


def token_arrays(role,folder,tok,source,source_pin):
    r=source['roles'][role]
    scope=features0.Scope(role,source_pin,r['blind_sha256'],r['questions'],r['components'] if role in TRAIN else None,
                          candidates=r['candidate_instances'])
    raw=io.read_bytes(folder/'tokens.private.npz',tok['tokens_sha256'],CAP)
    numeric=features0.lexical_arrays(raw,tok,scope)
    qref,kref,kinds,offsets,nq,nk=numeric
    need(not kinds.any(),'e451-native-single-sentence-type-inventories')
    if role in HELD:
        need(all(np.array_equal(kref[offsets[i]:offsets[i+1]],kref[offsets[i+1]:offsets[i+2]])
                 for i in range(0,r['questions'],2)),'e451-original-entire-twin-key-occurrence-order')
    return scope,numeric


def owner_labels(role,folder,r,pins,offsets):
    ensure_dir(folder,custody0.LABEL_ROSTER)
    label=safe(folder/'owner-labels.safe.json',pins['support_receipt_sha256'])
    needed={'study','role','blind_input_sha256','labels_sha256','questions','components'}
    need(set(label)==needed and label['study']==LABEL_STUDY and label['role']==role
         and label['blind_input_sha256']==r['blind_sha256'] and (label['questions'],label['components'])==(r['questions'],r['components']),
         'e451-original-E450-owner-support-receipt')
    raw=io.read_bytes(folder/'role-labels.private.jsonl',label['labels_sha256'],16*1024**2)
    groups,support=[],[]
    for i,row in enumerate(io.lines(raw,r['questions'])):
        need(type(row) is dict and set(row)=={'ordinal','component','support_ordinals'} and type(row['ordinal']) is int
             and row['ordinal']==i and io.pin(row['component']),'e451-original-endpoint-identity')
        ordinals=row['support_ordinals']
        need(type(ordinals) is list and bool(ordinals) and all(type(j) is int and 0<=j<offsets[i+1]-offsets[i] for j in ordinals)
             and ordinals==sorted(set(ordinals)),'e451-exact-support-local-ordinals')
        groups.append(row['component'])
        support.append(tuple(ordinals))
    need(len(set(groups))==r['components'] and all(sum(len(s)<=k for s in support)==r[f'endpoint_support_fits_at_{k}']
                                                   for k in (3,5)),'e451-source-components-and-individual-feasibility-stack')
    return tuple(groups),tuple(support),label['labels_sha256']


def read_numeric(role,opts,source,source_pin):
    r=source['roles'][role]
    tok=tokens(role,opts['tokens'],opts['token_sha256'],source,source_pin)
    scope,(qref,kref,kinds,offsets,nq,nk)=token_arrays(role,opts['tokens'],tok,source,source_pin)
    ensure_dir(opts['features'],custody0.FEATURE_ROSTER)
    f=safe(opts['features']/'encoding.safe.json',opts['encoding_sha256'])
    need(f['study']=='kam-finqa-frozen-e5-encoded-e419-v2' and f['role']==role
         and f['source_receipt_sha256']==opts['token_sha256'] and f['input_token_sha256']==tok['tokens_sha256']
         and f['encoder_revision']==custody0.E5_REVISION and f['dtype']=='FP32' and f['dimension']==384
         and f['canary']['same_shape_repeat_exact'] is True and f['canary']['duplicate_exact'] is True
         and f['native_ranked_or_any_labels_opened'] is False and f['query']['logical_sequences']==nq
         and f['passage']['logical_sequences']==nk,'e451-exact-stock-E419-role-features')
    query,key=features0.feature_arrays(io.read_bytes(opts['features']/'features.private.npz',f['features_sha256'],CAP),384,nq,nk)
    ensure_dir(opts['lexical'],custody0.LEXICAL_ROSTER)
    l=safe(opts['lexical']/'lexical-receipt.safe.json',opts['lexical_sha256'])
    need(l['study']==LEXICAL_STUDY and l['role']==role and l['protocol_sha256']==PROTOCOL
         and l['source_safe_sha256']==source_pin and l['token_receipt_sha256']==opts['token_sha256']
         and l['tokens_sha256']==tok['tokens_sha256'] and l['blind_input_sha256']==r['blind_sha256']
         and l['implementation_sha256']==digest((HERE/'lexical_e451.py').read_bytes())
         and l['gold_or_model_scores_opened'] is False and l['occurrence_geometry_exact'] is True,
         'e451-sentence-only-BM25-exact-source-and-token-role')
    with np.load(BytesIO(io.read_bytes(opts['lexical']/'lexical.private.npz',l['scores_sha256'],CAP)),allow_pickle=False) as x:
        need(len(x.files)==2 and set(x.files)=={'scores','candidate_indptr'} and x['candidate_indptr'].dtype==np.int64
             and np.array_equal(x['candidate_indptr'],offsets),'e451-BM25-frozen-local-order')
        lexical=x['scores']
    need(lexical.dtype==np.float64 and lexical.shape==kref.shape and np.isfinite(lexical).all() and (lexical>=0).all(),
         'e451-finite-original-index-lexical')
    pins={'token_receipt_sha256':opts['token_sha256'],'encoding_receipt_sha256':opts['encoding_sha256'],
          'lexical_receipt_sha256':opts['lexical_sha256'],'tokens_sha256':tok['tokens_sha256'],'features_sha256':f['features_sha256'],
          'lexical_scores_sha256':l['scores_sha256'],'source_safe_sha256':source_pin,'blind_input_sha256':r['blind_sha256']}
    if role in TRAIN:
        owner=source['support_pins'][role]
        groups,support,_=owner_labels(role,opts['labels'],r,owner,offsets)
        pins['owner_label_receipt_sha256']=owner['support_receipt_sha256']
    else:
        need('labels' not in opts,'e451-held-support-path-refused-by-numeric-ranking')
        groups,support=None,None
    return features0.Corpus(scope,query,key,qref,kref,kinds,offsets,groups,support,pins),lexical
