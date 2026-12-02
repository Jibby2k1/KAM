"""Authenticate archive inputs and reserve fresh E229 stories entirely in custodian storage."""
from argparse import ArgumentParser
from bisect import bisect_left
from collections import Counter
from hashlib import file_digest, sha256
import json
from pathlib import Path
import sys

import numpy as np


HERE=Path(__file__).resolve().parent
LOCK=HERE/'SOURCE_TIMING_LOCK.json'
DELIM=b'<|endoftext|>'
W=129


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def signature(raw):
    return sha256(raw).hexdigest()


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream,'sha256').hexdigest()


def checked(path,pin):
    raw=path.read_bytes()
    require(signature(raw)==pin,'A committed source file changed')
    return json.loads(raw)


def write(path,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
    with path.open('xb') as f:
        f.write(raw)
    path.chmod(0o600)
    return signature(raw)


def complete(payload):
    # The archive's trailing and leading fragments are intentionally excluded.
    left=payload.find(DELIM)
    while left>=0:
        start=left+len(DELIM)
        right=payload.find(DELIM,start)
        if right<0:
            break
        if right-start>=W:
            yield start,right
        left=right


def record(payload,l,r):
    return signature(payload[l:r].strip())


def touches(starts,l,r):
    i=bisect_left(starts,r)
    return i>0 and starts[i-1]+W>l


def training_groups(data):
    return {record(data,l,r) for l,r in complete(data)}


def replay_ld02(train,shards,intervals,reserved_windows,settings):
    # Same deterministic old draw recipe. Check the saved commitments before adding new roles.
    story_groups=training_groups(train)
    for split,blob in shards.items():
        story_groups.update(record(blob,l,r) for l,r in complete(blob) if touches(intervals[split],l,r))
    used=set(reserved_windows)
    out_groups=set(); out_windows=set(); results={}
    for split,(seed,n) in settings.items():
        blob=shards[split]
        spans=list(complete(blob))
        random=np.random.default_rng(seed)
        ids=[]; starts=[]; result=[]; rejects=Counter()
        for i in random.permutation(len(spans)):
            l,r=spans[i]
            if touches(intervals[split],l,r):
                rejects['old_window_overlaps_story']+=1
                continue
            group=record(blob,l,r)
            if group in story_groups:
                rejects['repeated_complete_story']+=1
                continue
            start=int(random.integers(l,r-W+1))
            win=blob[start:start+W]
            mark=signature(win)
            if mark in used or win in train:
                rejects['repeated_exact_window']+=1
                continue
            out_groups.add(group)
            out_windows.add(mark)
            story_groups.add(group)
            used.add(mark)
            ids.append(group)
            starts.append(start)
            result.append(win)
            if len(starts)==n:
                break
        require(len(starts)==n,'Unable to reproduce every historic LD02 story')
        results[split]={'one_window_per_complete_story':True,'windows':n,'scored_labels':n*(W-1),
                        'ordered_starts_sha256':signature(np.asarray(starts,dtype='<i8').tobytes()),
                        'ordered_complete_story_hashes_sha256':signature(''.join(ids).encode()),
                        'ordered_129_byte_window_sha256':signature(b''.join(result)),
                        'rejections_before_panel_filled':dict(rejects)}
    return results,story_groups,out_groups,out_windows


def fixed_hash(*fields):
    return signature('\x1f'.join(map(str,fields)).encode())


def fresh_role(train,blob,prior_intervals,prior_groups,opposite_groups,used_groups,used_windows,role,salt,n):
    spans=[]
    for i,(l,r) in enumerate(complete(blob)):
        h=record(blob,l,r)
        spans.append((fixed_hash(salt,'rank',role,h,i),i,h,l,r))
    rows=[]; offsets=[]; family=[]; excluded=Counter()
    for _,i,h,l,r in sorted(spans):
        if touches(prior_intervals,l,r):
            excluded['intersects_previous_registered_window']+=1
            continue
        if h in prior_groups or h in used_groups:
            excluded['same_complete_story_as_train_previous_or_selected']+=1
            continue
        if h in opposite_groups:
            excluded['same_complete_story_in_other_archived_shard']+=1
            continue
        start=l+int(fixed_hash(salt,'window',role,h,i),16)%(r-l-W+1)
        win=blob[start:start+W]
        check=signature(win)
        if check in used_windows or win in train:
            excluded['identical_train_previous_or_selected_129_bytes']+=1
            continue
        used_windows.add(check)
        used_groups.add(h)
        family.append(h)
        offsets.append(start)
        rows.append(win)
        if len(rows)==n:
            break
    receipts={'complete_source_story_candidates':len(spans),'new_complete_stories_selected':len(rows),
              'scored_labels':len(rows)*(W-1),'ordered_uint8_rows_sha256':signature(b''.join(rows)),
              'ordered_private_offsets_sha256':signature(np.asarray(offsets,dtype='<i8').tobytes()),
              'ordered_private_stripped_story_commitment_sha256':signature(''.join(family).encode()),
              'rejections_before_panel_filled':dict(excluded),'capacity_gate_met':len(rows)==n}
    return b''.join(rows),offsets,receipts


def authority(args,cfg):
    prior=checked(args.ld02/'manifest.json',cfg['ld02_manifest_sha256'])
    require(prior['source_sha256']==cfg['ld02_source_sha256']['audit_kam_tinystories_representation.py'] and
            prior['registered_dataset_manifests_sha256']==cfg['source_registry_sha256'] and
            prior['historical_source_snapshot']==cfg['history_commit'] and prior['corpus']==cfg['corpus'] and
            prior['context']==W-1 and prior['tokenizer_sha256']==cfg['byte_tokenizer_spec_sha256'],
            'LD02 role, old tokenizer or historical corpus differs')
    scripts=args.ld02/'scripts'
    require(all(digest(scripts/n)==h for n,h in cfg['ld02_source_sha256'].items()),'Historical helper source differs')
    sys.path.insert(0,str(scripts.resolve()))
    import audit_kam_tinystories_representation as legacy
    require(Path(legacy.__file__).resolve().parent==scripts.resolve() and
            legacy.pilot.history_files(args.history)==prior['historical_python_files_sha256'],
            'Archive Python source identities differ')
    registry=args.ld02/'registry'
    older=[checked(p,cfg['source_registry_sha256'][p.name]) for p in legacy.source_paths(registry)]
    require(older[0]['tokenizer_sha256']==cfg['byte_tokenizer_spec_sha256'] and
            all(x['corpus']==cfg['corpus'] for x in older[1:]),'Earlier source reservation is outside the archive')
    for split,(name,s,d) in cfg['corpus'].items():
        p=args.corpus/name
        require(p.stat().st_size==s and digest(p)==d,'Archive corpus size or sha differs')
    return prior,older,legacy


def freeze_train_starts(train,work,cfg):
    import torch

    data=np.frombuffer(train,dtype=np.uint8)
    pins={}
    for t in cfg['seeds']:
        g=torch.Generator(device='cpu').manual_seed(t+cfg['fit_train_order_seed_offset'])
        starts=torch.stack([torch.randint(0,len(data)-W,(cfg['batch'],),generator=g)
                            for _ in range(cfg['fit_steps'])]).numpy().astype('<i8',copy=False)
        path=work/f'starts-{t}.npy'
        state=sha256()
        index=np.arange(W)
        for batch_starts in starts:
            state.update(data[batch_starts[:,None]+index].tobytes())
        with path.open('xb') as f:
            np.save(f,starts,allow_pickle=False)
        path.chmod(0o600)
        pins[str(t)]={'ordered_starts_file_sha256':digest(path),'ordered_train_window_stream_sha256':state.hexdigest(),
                      'steps':len(starts),'next_byte_labels':len(starts)*cfg['batch']*(W-1)}
    return pins


def main(args):
    cfg=checked(LOCK,args.lock)
    require(__debug__ and cfg['study']=='kam-e229-causal-qk-direction-only-v1' and cfg['story_window_bytes']==W,
            'Wrong locked source code or scope')
    prior,earlier,legacy=authority(args,cfg)
    train=(args.corpus/cfg['corpus']['train'][0]).read_bytes()
    shards={k:(args.corpus/cfg['corpus'][k][0]).read_bytes() for k in ('validation','test')}
    require(all(signature(raw)==cfg['corpus'][k][2] for k,raw in {'train':train,**shards}.items()),
            'Source changed between global provenance verification and local open')
    intervals,reserved_windows,prior_summary=legacy.prior(shards,*earlier)
    require(prior_summary==prior['heldout_reservations'],'Old registered intervals did not reproduce')
    ld02,prior_groups,ld02_groups,ld02_windows=replay_ld02(train,shards,intervals,reserved_windows,legacy.PANEL)
    require(ld02==prior['sealed_story_panels'],'Exact original LD02 roles did not reproduce')
    used_windows=set(reserved_windows)|ld02_windows
    used_groups=set()
    other={k:{record(raw,l,r) for l,r in complete(raw)} for k,raw in shards.items()}
    role_data={}
    for role,key in cfg['source_panels_by_role'].items():
        opposite=other['test' if key=='validation' else 'validation']
        role_data[role]=fresh_role(train,shards[key],intervals[key],prior_groups,opposite,used_groups,used_windows,
                                   role,cfg['source_salt'],cfg['stories_per_panel'])
    report={role:metadata for role,(_,_,metadata) in role_data.items()}
    passed=all(r['capacity_gate_met'] for r in report.values())
    args.output.mkdir(mode=0o700)
    fit_seals=None; held_pin=None
    if passed:
        fit=args.output/'fit-only-private'; custody=args.output/'custodian-unreleased-held-plan'
        fit.mkdir(mode=0o700); custody.mkdir(mode=0o700)
        data,_,_=role_data['development']
        with (fit/'development.npy').open('xb') as stream:
            np.save(stream,np.frombuffer(data,dtype=np.uint8).reshape(-1,W),allow_pickle=False)
        (fit/'development.npy').chmod(0o600)
        report['development']['private_numpy_file_sha256']=digest(fit/'development.npy')
        _,held_starts,meta=role_data['held']
        held_pin=write(custody/'held-replay-plan-private.json',{
            'study':cfg['study'],'lock_sha256':args.lock,'expected_source_split':'test',
            'source_file_sha256':cfg['corpus']['test'][2],'private_ordered_offsets':held_starts,
            'ordered_held_rows_sha256':meta['ordered_uint8_rows_sha256'],'row_width':W,
            'release_requires_separate_complete_fit_receipt_for_all_twelve_cells':True})
        fit_seals=freeze_train_starts(train,fit,cfg)
    source={
        'study':cfg['study'],'source_and_timing_lock_sha256':args.lock,
        'status':'source-capacity-admitted-private' if passed else 'source-capacity-stop',
        'only_copy_aggregate_json_to_release':True,'model_or_historical_prediction_opened':False,
        'archive_corpus_pins':cfg['corpus'],'ld02_manifest_sha256':cfg['ld02_manifest_sha256'],
        'old_registries_and_complete_ld02_roles_verified':True,'historic_reserved_window_counts':prior_summary,
        'ld02_exact_extra_story_and_window_counts':[len(ld02_groups),len(ld02_windows)],
        'ld02_panel_commitments_match':True,'fresh_role_counts_and_commits':report,
        'source_roles_fit_dev_custodian_separated':passed,'held_model_readable_array_written':False,
        'held_private_offset_plan_commitment':held_pin,'no_held_release_tool_present':True,
        'fit_ordered_train_stream_commitments':fit_seals,'story_text_or_sample_ids_in_receipt':False,
    }
    print(write(args.output/'source-qualification.json',source))
    if not passed:
        raise SystemExit(2)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    for key in ('history','ld02','corpus','output'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--lock',required=True)
    main(parser.parse_args())
