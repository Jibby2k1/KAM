"""Owner-only bridges for the already sealed QuaRTz and PIQA reader scores."""
from argparse import ArgumentParser
from hashlib import sha256
from importlib import import_module
import json
import os
from pathlib import Path
from types import SimpleNamespace
import sys


HERE=Path(__file__).resolve().parent
PROTOCOL='729df654a49f64542deb6b5abbb4dab74c22a536f809d82c9ba1c1a4cc8a267a'
REGISTRY='379f892c81f8141e230b9e8776c1a49478267e32a3de9a656c9ef4e04f126d52'
QUARTZ='33411c79a7a08ca72720734050f11b99ddf80ecea65af6cea0952bb9ffc7ce8e'
QUARTZ_ORDER='61b877a5c2359734bc928b04b76e27a248fe5c9fa3590b4e6a0e344452050f6e'
QUARTZ_READER='8ff96665e972769495253573ef8e3028c909af87b2d9f1efd4d9231111f1b099'
PIQA='07b994520bc9b89f047955291043b074ec2843c93977599bae672b151de6db8e'
PIQA_SEAL='fac26714569dcbebc7fd6679596e301fbfb655ffbc649fa2c84fe863365a4e3f'
PIQA_KEY_RECEIPT='63299ba4678eeda1480cf8b9dce8e20573e5e8ca275132841dd7cac3f3ae1554'
DIRECTIONS=('quartz-to-piqa','piqa-to-quartz')
AUTH='owner-local-sealed-PIQA-QuaRTz-label-replay-only'


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def encode(body):
    return (json.dumps(body,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()


def digest(raw):
    return sha256(raw).hexdigest()


def public_read(path,commitment):
    paper=path.read_bytes()
    require(not path.is_symlink() and digest(paper)==commitment,'published_parent_record_changed')
    return json.loads(paper)


def imports(args):
    for parent in (args.piqa,args.quartz):
        sys.path.insert(0,str(parent.resolve()))
    p=import_module('score_e346')
    q=import_module('grade_e334')
    for folder,module,name in ((args.piqa,p,'score_e346.py'),(args.quartz,q,'grade_e334.py')):
        require(Path(module.__file__).resolve()==folder.resolve()/name,'pre-existing_parent_verifier_shadowed')
    return p,q


def authenticated(args):
    require(digest((HERE/'PROSPECTIVE_E352.md').read_bytes())==PROTOCOL,'registered_replay_protocol_changed')
    p,q=imports(args)
    qp=args.quartz
    pp=args.piqa
    qa=public_read(qp/'collected'/'aggregate.safe.json',QUARTZ)
    qo=public_read(args.quartz_order,QUARTZ_ORDER)
    pa=public_read(pp/'aggregate-owner-replay-v1.safe.json',PIQA)
    require(qa['checkpoint_registry_sha256']==pa['frozen_reader_seals']['checkpoint_registry_sha256']==REGISTRY and
            qa['rows']==384 and qo['rows']==384 and pa['frozen_reader_seals']['native_rows']==1838 and
            qa['training_answer_key_values_read']==qa['official_test_objects_opened']==pa['test_objects']==0 and
            qo['E334_aggregate_sha256']==QUARTZ and qo['reader_receipt_sha256']==QUARTZ_READER,
            'original_registry_scope_or_validation_split_changed')
    q.contract.authenticate_protocol()
    engine=q.contract.verify_parent(args.e314)
    registry=q.contract.decode((engine/'engine'/'checkpoints.json').read_bytes())['models']
    qrows,qops=q.sealed_readers(qp/'collected'/'owner-results-v1',qp/'owner-inference-v1'/'reader-receipt.json',
                                QUARTZ_READER,registry)
    require(json.loads(encode(qops))==qa['operations'] and q.contract.CONDITIONS[0]=='full' and q.contract.LAYOUTS==('native','mirror')
            and qa['reader_receipt_sha256']==QUARTZ_READER,'QuaRTz_original_slots_or_terminal_seals_changed')
    qreceipt=q.read_bound(qp/'owner-inference-v1'/'reader-receipt.json',QUARTZ_READER,16000)
    require(qreceipt['candidate_token_ids']==[362,426],'QuaRTz_displayed_A_B_token_ids_changed')
    full=[a[:,0,:,:].tolist() for a in qrows]
    require(all(len(a)==384 and all(len(pair)==len(pair[0])==len(pair[1])==2 for pair in a) for a in full),
            'native_QuaRTz_letter_layout_geometry_changed')

    paargs=SimpleNamespace(results=pp/'owner-collected-v2'/'results-v1',inference=pp/'owner-inference-v2',
                           e334=qp,e314=args.e314,qualification=pp/'owner-collected-v2'/'seven-qualified-v1.safe.json',
                           qualification_sha256=PIQA_SEAL)
    rows,wire,receipt=p.replay_seven(paargs)
    require(receipt==pa['frozen_reader_seals'] and pa['qualification_sha256']==PIQA_SEAL and
            receipt['letter_token_ids']==[362,426] and
            [r['model_key'] for r in receipt['operations']]==list(q.CHECKPOINT_KEYS),
            'PIQA_original_receipt_or_model_slot_attestation_changed')
    letters=[]
    for slot in rows:
        views=[row for row in slot if row['mode'] in ('letter-native','letter-mirror')]
        require(len(views)==2*1838,'PIQA_original_letter_denominator_changed')
        pairs=[]
        for i in range(1838):
            a,b=views[2*i:2*i+2]
            require((a['ordinal'],b['ordinal'],a['mode'],b['mode'])==
                    (i,i,'letter-native','letter-mirror'),'PIQA_full_letter_pair_order_changed')
            pairs.append([a['logits'],b['logits']])
        letters.append(pairs)

    return {'quartz':full,'piqa':letters},{'quartz':qa,'piqa':pa,'quartz_order':qo},{'piqa':p,'quartz':q}


def original_gold(args,mods):
    p,q=mods['piqa'],mods['quartz']
    stage=args.quartz_source
    yq,_rows,gq=q.open_owner_gold(stage/'owner-views-v1',stage/'owner-audit-v1'/'independent-order.safe.json',
                                  stage/'owner-objects-v1'/'validation.parquet')
    psrc,partition=p.replay_source(args.piqa/'owner-prompts-v1')
    pkey=args.piqa/'owner-key-v1'
    authority,pin=p.read_doc(pkey/'key.safe.json',32000,PIQA_KEY_RECEIPT)
    require(authority['status']=='official_PIQA_validation_key_qualified' and authority['label_values']==1838 and
            authority['qualification_sha256']==PIQA_SEAL and authority['official_key_git_sha1']==p.GOLD_GIT_ID and
            authority['key_output_or_egress'] is False and authority['training_objects']==authority['test_objects']==0 and
            pin==PIQA_KEY_RECEIPT,'original_frozen_PIQA_gold_binding_changed')
    yp=p.labels(p.read_owner(pkey/'validation-labels.owner.lst',p.GOLD_BYTE_COUNT,authority['key_sha256']))
    gp=[None]*len(yp)
    for group in partition:
        for i in group:
            gp[i]=group[0]
    require(len(yq)==len(gq)==384 and len(set(gq))==41 and
            len(yp)==len(gp)==1838 and len(set(gp))==psrc['duplicate_groups']==1801,
            'published_parent_group_or_label_denominators_changed')
    return {'quartz':(yq,gq),'piqa':(yp,gp)}


def baseline_counts(wire,truth):
    n,m,z,b=0,0,0,0
    nt,mt,zt=0,0,0
    for ((a0,b0),(a1,b1)),y in zip(wire,truth,strict=True):
        d0,d1=a0-b0,a1-b1
        first=int(d0<0)
        second=int(d1>=0)
        combined=int(d0<d1)
        n+=first==y
        m+=second==y
        z+=combined==y
        b+=first==second==y
        nt+=d0==0
        mt+=d1==0
        zt+=d0==d1
    return {'native':n,'mirror':m,'pooled':z,'both':b,'native_tie':nt,'mirror_tie':mt,'pooled_tie':zt}


def raw_parity(scores,counts,golds,mods):
    for dataset in ('quartz','piqa'):
        y,groups=golds[dataset]
        names=mods['quartz'].CHECKPOINT_KEYS
        for i,wire in enumerate(scores[dataset]):
            if dataset=='quartz':
                reference=counts['quartz_order']['per_reader'][names[i]]['all']['counts']
            else:
                reference=counts['piqa']['results']['per_reader'][i]['alphabetic']['all']['counts']
            checks=baseline_counts(wire,y)
            require(all(v==reference[k] for k,v in checks.items()),'parent_raw_accuracy_or_exact_tie_count_changed')
    return True


def options(p):
    for name in ('quartz','quartz-source','quartz-order','piqa','e314'):
        p.add_argument('--'+name,type=Path,required=True)


def sealed_input(args,metrics,root,*,existing):
    scores,references,mods=authenticated(args)
    forward=((DIRECTIONS[0],'quartz','piqa',QUARTZ,PIQA),(DIRECTIONS[1],'piqa','quartz',PIQA,QUARTZ))
    donors,predicted,payloads={},{},{}
    write=mods['piqa'].seal
    for name,src,_dst,pin,_inpin in forward:
        donor=metrics.fit_donor(scores[src],direction=name,source_sha256=pin)
        donors[name]=donor
        file=root/f'{name}.donor.safe.json'
        raw=metrics.canonical_bytes(donor)
        if existing:
            require(file.is_file() and not file.is_symlink() and file.read_bytes()==raw,
                    'durable_donor_only_receipt_changed')
        else:
            write(file,raw)
        payloads[file.name]=digest(raw)
    for name,_src,dst,_pin,inpin in forward:
        prepared=metrics.seal_recipient(scores[dst],donors[name],direction=name,source_sha256=inpin,
                                         encoding='displayed_logits')
        predicted[name]=prepared
        receipt=prepared.receipt
        file=root/f'{name}.prediction.safe.json'
        raw=metrics.canonical_bytes(receipt)
        if existing:
            require(file.is_file() and not file.is_symlink() and file.read_bytes()==raw,
                    'durable_recipient_label_free_prediction_receipt_changed')
        else:
            write(file,raw)
        payloads[file.name]=digest(raw)
    signed={'study':'kam-e352-letter-offset-transfer-v1','protocol_sha256':PROTOCOL,
            'source_receipts':{'quartz':QUARTZ,'quartz_order':QUARTZ_ORDER,'piqa':PIQA},
            'checkpoint_registry_sha256':REGISTRY,'owner_label_free_stage_complete':True,
            'key_opened':False,'fit_sources_then_prediction_only_receipts_sha256':payloads}
    proof=root/'label-free-seal.safe.json'
    if existing:
        required=set(payloads)|{proof.name}
        require({p.name for p in root.iterdir()}==required and
                public_read(proof,args.label_free_sha256)==signed,'combined_prekey_receipts_not_durable_and_exact')
    else:
        print(write(proof,encode(signed)))
    return scores,references,mods,predicted,signed


def main():
    p=ArgumentParser(description=__doc__)
    options(p)
    stages=p.add_subparsers(dest='phase',required=True)
    first=stages.add_parser('predictions')
    first.add_argument('--seals',type=Path,required=True)
    outcome=stages.add_parser('grade')
    outcome.add_argument('--seals',type=Path,required=True)
    outcome.add_argument('--label-free-sha256',required=True)
    outcome.add_argument('--output',type=Path,required=True)
    outcome.add_argument('--authorization',required=True)
    a=p.parse_args()
    os.umask(0o077)
    try:
        metrics=import_module('offset_e352')
        if a.phase=='predictions':
            a.seals.mkdir(mode=0o700)
            sealed_input(a,metrics,a.seals,existing=False)
            return
        require(a.authorization==AUTH,'original_label_owner_replay_authority_required')
        scores,references,mods,prepared,prekey=sealed_input(a,metrics,a.seals,existing=True)
        original=original_gold(a,mods)
        baseline=raw_parity(scores,references,original,mods)
        reports={}
        for name,target in zip(DIRECTIONS,('piqa','quartz'),strict=True):
            y,groups=original[target]
            frozen=prepared[name]
            reports[name]=metrics.grade_recipient(frozen,y,groups,
                        expected_receipt_sha256=frozen.receipt['receipt_sha256'])
        final={'study':prekey['study'],'protocol_sha256':PROTOCOL,'qualification_sha256':a.label_free_sha256,
               'prekey_stage':prekey,'prespecified_recipient_directions':reports,'both_parent_baseline_reader_checks':baseline,
               'ordinary_author_validation_key_values_replayed':{'quartz':384,'piqa':1838},
               'official_test_data_or_original_training_keys_opened':False,'raw_data_exported':False}
        print(mods['piqa'].seal(a.output,encode(final)))
    except (OSError,ValueError,TypeError,KeyError,ImportError,RuntimeError,IndexError):
        raise SystemExit('Cross-benchmark letter-offset replay stopped at a preserved input or seal.') from None


if __name__=='__main__':
    main()
