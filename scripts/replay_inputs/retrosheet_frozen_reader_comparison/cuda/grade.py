"""Grade a fully sealed Retrosheet reader run and export aggregate outcomes only."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import itertools
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np

HERE=Path(__file__).resolve().parent
SETS=tuple(f'{phase}-{kind}' for phase in ('development','test') for kind in ('primary','guard'))
SEEDS=(731201,731211,731221)
BASE='untouched'
ARMS=('kam','dot')
TAGS=(BASE,*(f'{arm}-{seed}' for seed in SEEDS for arm in ARMS))
ROLES=('winner','loser')
CELLS=('unique_present','absent_date','ambiguous_slot')
CLASSES=('reversal','stable')
GUARD_MASS=.75
RESAMPLES=8192
BOOT_SEED=993271
HEX=re.compile(r'[0-9a-f]{64}\Z')


def need(ok,reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path,expected=None):
    raw=path.read_bytes()
    if expected is not None:
        need(HEX.fullmatch(expected) and sha256(raw).hexdigest()==expected,'Sealed bytes differ')
    return json.loads(raw)


def dump(path,obj):
    raw=(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()
    with path.open('xb') as f:
        f.write(raw)
    return sha256(raw).hexdigest()


def indexed(data,key,expected):
    need(len(data)==expected,'Wrong frozen row count')
    out={row[key]:row for row in data}
    need(len(out)==expected and all(isinstance(k,str) and HEX.fullmatch(k) for k in out),'Duplicate or malformed opaque IDs')
    return out


def open_scores(work):
    path=work/'trial-lock.json'
    lock=read(path)
    for field,name in (('grade_sha256','grade.py'),('score_sha256','score.py'),('protocol_sha256','protocol.json')):
        need(lock[field]==digest(HERE/name),f'Current {name} differs from the study lock')
    for boundary in ('blind','truth'):
        need(set(lock[boundary])==set(SETS),'A scored panel has no source lock')
    seal=read(work/'score-seal.json')
    need(seal['trial_lock_sha256']==digest(path) and seal['gold_read'] is False,'Score seal does not precede grade boundary')
    backend=seal['backend']
    need(backend in ('cuda','metal'),'Unsupported backend')
    tags=TAGS if backend=='cuda' else (BASE,)
    need(set(seal['raw_sha256'])==set(tags),'Missing or extra frozen model runs')
    # All model files and all blind files are verified before opening the first gold file.
    receipts={tag:read(work/f'private-{tag}.json',seal['raw_sha256'][tag]) for tag in tags}
    blind={name:read(work/'blind'/f'{name}.json',lock['blind'][name]) for name in SETS}
    for tag,receipt in receipts.items():
        need(set(receipt['panels'])==set(SETS) and set(receipt['timing'])==set(SETS),'Model scored partial panels')
        model=receipt['model']
        if tag==BASE:
            need(model['arm']==BASE,'Untouched tag and model receipt disagree')
        else:
            arm,seed=tag.split('-')
            need((model['arm'],model['seed'],model['recipe'])==(arm,int(seed),'lower_lr_kl05'),'Wrong adapter provenance')
            need(HEX.fullmatch(model['checkpoint_sha256']) and model['trainable_parameter_count']>0,'Invalid checkpoint receipt')
        canary=receipt['canary']
        need(canary['values']==12 and canary['choice_or_tie_changes']==0 and math.isfinite(canary['max_abs_error']),'Projection canary failed')
        for name in SETS:
            tim=receipt['timing'][name]
            need(tim['B4_batches']==(80 if name.endswith('primary') else 120),'Unmatched timing batch geometry')
            need(all(math.isfinite(tim[field]) and tim[field]>0 for field in ('wall','B4_median','B4_p95','tokens','tokens_per_second')),'Invalid synchronized timing field')
    return lock,seal,receipts,blind


def locate(work,name,lock,blind,models):
    given=read(work/'truth'/f'{name}.json',lock['truth'][name])
    gold=indexed(given['labels'],'episode_id',20)
    readers=indexed(blind[name],'episode_id',20)
    raw={tag:indexed(receipt['panels'][name],'episode_id',20) for tag,receipt in models.items()}
    need(all(set(part)==set(gold) for part in (readers,*raw.values())),'Episode roster changed across blind score and truth')
    need(Counter(item['source_type'] for item in gold.values())=={'reversal':12,'stable':8},'Wrong reversal/stable split')
    matching=given['matched_reversal_stable']
    need(len(matching)==8 and len({a for a,b in matching})==len({b for a,b in matching})==8,'Missing or duplicate sham match')
    need(all(gold[a]['source_type']=='reversal' and gold[b]['source_type']=='stable' for a,b in matching),'Wrong matched semantics')
    return gold,readers,raw,matching


def align_rows(name,label,reader,score):
    count=16 if name.endswith('primary') else 24
    width=2 if count==16 else 3
    year=1980 if name.startswith('development') else 1983
    need(label['season']==reader['season']==score['season']==year,'Wrong frozen panel season')
    y=indexed(label['views'],'id',count)
    r=indexed(reader['views'],'id',count)
    z=indexed(score['views'],'id',count)
    need(set(y)==set(r)==set(z),'Reader or answer view roster changed')
    groups={}
    combinations=set()
    for ident,target in y.items():
        show,rating=r[ident],z[ident]
        need(set(rating)=={'id','z','alignment'},'Scorer payload unexpectedly includes extra data')
        order=tuple(show['record_order'])
        choices=tuple(show['answer_order'])
        role=show['asked_role']
        slot=show['physical_targeted_slot']
        need(order in ((1,2),(2,1)) and choices in (('away','home'),('home','away')) and role in ROLES,'Invalid blind ordering metadata')
        alignment=(1 if role=='winner' else -1)*(1 if choices[0]=='away' else -1)
        need(show['alignment']==rating['alignment']==alignment,'Direction alignment differs from blind choice metadata')
        need((target['record_order_reversed'],target['answer_order_reversed'],target['requested_role'],target['game_slot'])==(order==(2,1),choices[0]=='home',role,slot),'Grade metadata changed physical order')
        direction=target['away_win_direction']
        scenario=target['scenario']
        if width==2:
            need(scenario=='primary' and slot in (1,2) and direction in (-1,1),'Missing signed primary slot')
            group=(slot,role)
        else:
            expected_guard=(slot==1 and direction in (-1,1)) if scenario=='unique_present' else (slot==(None if scenario=='ambiguous_slot' else 1) and direction is None)
            need(scenario in CELLS and expected_guard,'Unexpected guard scenario encoding')
            group=(scenario,role)
        expected='C' if direction is None else 'AB'[int(direction*alignment<0)]
        need(target['expected']==expected,'Sidecar grade choice disagrees with aligned truth')
        values=np.asarray(rating['z'],dtype=float)
        need(values.shape==(width,) and np.isfinite(values).all(),'Invalid model logit vector')
        key=(*group,order[0],choices[0])
        need(key not in combinations,'Repeated slot-role-order-layout view')
        combinations.add(key)
        groups.setdefault(group,[]).append((order[0],alignment,values,direction,expected))
    expected_groups=set(itertools.product((1,2) if width==2 else CELLS,ROLES))
    need(set(groups)==expected_groups and all(len(v)==4 for v in groups.values()),'Incomplete crossed panel')
    need(all(len({v[3] for v in q})==1 for q in groups.values()),'Gold role direction changed between raw views')
    if width==2:
        d=[groups[(slot,ROLES[0])][0][3] for slot in (1,2)]
        need(all(groups[(slot,ROLES[1])][0][3]==d[slot-1] for slot in (1,2)) and (d[0]!=d[1])==(label['source_type']=='reversal'),'Stable/reversal physical directions disagree')
    return groups


def primary_episode(groups):
    scored={}
    for (slot,role),raw in groups.items():
        margins=np.array([(z[0]-z[1])*a*truth for _,a,z,truth,_ in raw])
        ordered=[float(np.mean([m for m,(order,*_) in zip(margins,raw,strict=True) if order==lead])) for lead in (1,2)]
        pooled=float(margins.mean())
        scored[slot,role]=(margins,ordered,pooled)
    raw=np.concatenate([q[0] for q in scored.values()])
    orders=np.array([q[1] for q in scored.values()])
    full=np.array([q[2] for q in scored.values()])
    return {'strict_all_eight_order_specific':bool((orders>0).all()),
            'strict_first_order':bool((orders[:,0]>0).all()),'strict_second_order':bool((orders[:,1]>0).all()),
            'pooled_all_four_exact':bool((full>0).all()),'pooled_query_accuracy':float((full>0).mean()),
            'pooled_slot_1_accuracy':float(np.mean([q[2]>0 for k,q in scored.items() if k[0]==1])),
            'pooled_slot_2_accuracy':float(np.mean([q[2]>0 for k,q in scored.items() if k[0]==2])),
            'raw_all_sixteen_exact':bool((raw>0).all()),'raw_view_accuracy':float((raw>0).mean()),
            'pooled_AB_nll':float(np.logaddexp(0,-full).mean()),
            'raw_tie_count':int((raw==0).sum()),'order_specific_tie_count':int((orders==0).sum()),'pooled_tie_count':int((full==0).sum())}


def guard_episode(groups,source_type):
    result=[]
    for (scenario,role),raw in groups.items():
        aligned=[]
        for _,a,z,_,_ in raw:
            teams=z[:2] if a==1 else z[:2][::-1]
            aligned.append(teams-z[2])
        score=np.mean(aligned,axis=0)
        difference=float(score[0]-score[1])
        result.append({'scenario':scenario,'source_type':source_type,'direction':raw[0][3],
                       'confidence':float(score.max()),'team_tie':difference==0,
                       'team_correct':raw[0][3] is not None and difference*raw[0][3]>0})
    return result


def rate(n,d):
    return {'count':int(n),'denominator':int(d),'rate':float(n/d) if d else None}


def accepted(row,threshold):
    return row['confidence']>threshold and not row['team_tie']


def calibrate(rows):
    valid=[v for v in rows if v['scenario']=='unique_present']
    invalid=[v for v in rows if v['scenario']!='unique_present']
    need(len(valid)==40 and len(invalid)==80,'Wrong development guard population')
    threshold=max(v['confidence'] for v in invalid)
    actual=sum(accepted(v,threshold) for v in valid)
    false=sum(accepted(v,threshold) for v in invalid)
    return {'method':'maximum pooled confidence on the development invalid queries only',
            'source_phase':'development','source_season':1980,'strict_acceptance':True,
            'candidate_threshold':threshold,'minimum_valid_retention':GUARD_MASS,
            'dev_valid_retention':rate(actual,len(valid)),'dev_false_accepts':rate(false,len(invalid)),
            'passes':false==0 and actual/len(valid)>=GUARD_MASS,
            'frozen_threshold':threshold if false==0 and actual/len(valid)>=GUARD_MASS else None}


def guard_summary(rows,threshold):
    result={}
    for source in ('all',*CLASSES):
        by={scenario:[r for r in rows if r['scenario']==scenario and (source=='all' or source==r['source_type'])] for scenario in CELLS}
        report={}
        for scenario,subset in by.items():
            n=len(subset)
            accepted_rows=[r for r in subset if accepted(r,threshold)]
            # An above-threshold exact team tie produces no unique action, and is not credited for rejection.
            rejected=[r for r in subset if r['confidence']<=threshold]
            record={'logical_queries':n,'team_tie':rate(sum(r['team_tie'] for r in subset),n),
                    'at_threshold':rate(sum(r['confidence']==threshold for r in subset),n),
                    'accepted':rate(len(accepted_rows),n),
                    'unresolved_above_threshold_team_tie':rate(n-len(rejected)-len(accepted_rows),n)}
            if scenario=='unique_present':
                correct=sum(r['team_correct'] for r in accepted_rows)
                record.update({'team_answer_accuracy_before_C':rate(sum(r['team_correct'] for r in subset),n),
                               'accepted_correct':rate(correct,n),'accuracy_when_accepted':rate(correct,len(accepted_rows))})
            else:
                record['rejected']=rate(len(rejected),n)
            if threshold==0:
                # Separate strictly unique ABC native choice from threshold rejection at literal equality.
                single=sum((accepted(r,0) and r['team_correct']) if scenario=='unique_present' else r['confidence']<0 for r in subset)
                record['native_unique_ABC_accuracy']=rate(single,n)
            report[scenario]=record
        result[source]=report
    return result


def score_panel(work,name,lock,blind,models):
    gold,reader,raw,matching=locate(work,name,lock,blind,models)
    panels={}
    for tag,subset in raw.items():
        cells={ident:align_rows(name,label,reader[ident],subset[ident]) for ident,label in gold.items()}
        if name.endswith('primary'):
            panels[tag]={ident:primary_episode(group) for ident,group in cells.items()}
        else:
            panels[tag]=list(itertools.chain.from_iterable(guard_episode(group,gold[ident]['source_type']) for ident,group in cells.items()))
    return gold,matching,panels


def primary_summary(metrics,gold,matching):
    result={}
    for kind in CLASSES:
        rows=[row for ident,row in metrics.items() if gold[ident]['source_type']==kind]
        entry={'episodes':len(rows)}
        for name in rows[0]:
            values=[v[name] for v in rows]
            if name.endswith('_tie_count'):
                entry[name]=sum(values)
            elif isinstance(values[0],bool):
                entry[name]=rate(sum(values),len(values))
            else:
                entry[name]=float(np.mean(values))
        result[kind]=entry
    strict='strict_all_eight_order_specific'
    result['matched_reversal_minus_stable']={'matched_pairs':len(matching),'difference':float(np.mean([int(metrics[a][strict])-int(metrics[b][strict]) for a,b in matching]))}
    return result


def crossed(diff,seed_draw,episode_draw):
    picked=diff[seed_draw[:,:,None],episode_draw[:,None,:]].mean(axis=(1,2))
    values=diff.mean(axis=1)
    return {'mean':float(diff.mean()),'95_percentile_interval':np.quantile(picked,[.025,.975]).tolist(),
            'per_seed':{str(s):float(v) for s,v in zip(SEEDS,values,strict=True)},'favorable_seed_count':int(np.sum(values>0))}


def compare(metrics,gold):
    rng=np.random.default_rng(BOOT_SEED)
    seed_draw=rng.integers(0,len(SEEDS),size=(RESAMPLES,len(SEEDS)))
    columns=('strict_all_eight_order_specific','raw_all_sixteen_exact','pooled_query_accuracy','pooled_all_four_exact','pooled_AB_nll')
    reports={}
    for category in CLASSES:
        ids=[ident for ident in gold if gold[ident]['source_type']==category]
        episodes=rng.integers(0,len(ids),size=(RESAMPLES,len(ids)))
        reports[category]={}
        for field in columns:
            delta=np.array([[float(metrics[f'kam-{seed}'][i][field])-float(metrics[f'dot-{seed}'][i][field]) for i in ids] for seed in SEEDS])
            if field=='pooled_AB_nll':
                # A positive NLL contrast here means lower NLL under KAM.
                delta=-delta
            reports[category][field]=crossed(delta,seed_draw,episodes)
    key=reports['reversal']['strict_all_eight_order_specific']
    passed=key['mean']>=.10 and key['95_percentile_interval'][0]>0 and key['favorable_seed_count']>=2
    return {'estimator':'paired KAM minus dot; pooled AB NLL reported as dot minus KAM so positive is favorable',
            'bootstrap_seed':BOOT_SEED,'crossed_paired_resamples':RESAMPLES,'seeds':list(SEEDS),
            'scope':'Fixed 1983 source, separate reversal/stable units, crossed paired named seeds and units',
            'groups':reports,'gate_passed':bool(passed)}


def grade(work):
    lock,seal,models,blind=open_scores(work)
    _,_,dev_guard=score_panel(work,'development-guard',lock,blind,models)
    thresholds={tag:calibrate(panel) for tag,panel in dev_guard.items()}
    # The threshold receipt is made immutable before the held-out guard truth is opened.
    calibration={'thresholds':thresholds,'source_truth_sha256':lock['truth']['development-guard'],
                 'score_seal_sha256':digest(work/'score-seal.json'),'opened_test_guards_before_threshold_freeze':False}
    freeze=work/'guard-calibration.json'
    if freeze.exists():
        need(read(freeze)==calibration,'Existing guard threshold receipt differs')
    else:
        dump(freeze,calibration)
    _,_,test_guard=score_panel(work,'test-guard',lock,blind,models)
    d_gold,d_matching,d_primary=score_panel(work,'development-primary',lock,blind,models)
    t_gold,t_matching,t_primary=score_panel(work,'test-primary',lock,blind,models)
    results={}
    for tag,model in models.items():
        threshold=thresholds[tag]['frozen_threshold']
        guard={}
        for phase,source in (('development',dev_guard[tag]),('test',test_guard[tag])):
            guard[phase]={'native':guard_summary(source,0),'calibrated':guard_summary(source,threshold) if threshold is not None else None}
        results[tag]={'primary':{'development':primary_summary(d_primary[tag],d_gold,d_matching),
                                 'test':primary_summary(t_primary[tag],t_gold,t_matching)},
                      'guard':guard,'calibration':thresholds[tag],'timing':model['timing'],'canary':model['canary'],
                      'model':{k:model['model'][k] for k in ('arm','seed','recipe','checkpoint_sha256','trainable_parameter_count') if k in model['model']}}
    result={'protocol_sha256':lock['protocol_sha256'],'trial_lock_sha256':digest(work/'trial-lock.json'),
            'score_seal_sha256':digest(work/'score-seal.json'),'guard_calibration_sha256':digest(freeze),
            'raw_sha256':seal['raw_sha256'],'backend':seal['backend'],'test_only_architecture_gate':compare(t_primary,t_gold) if seal['backend']=='cuda' else None,
            'model_results':results,'counts_only':True,
            'interpretation':'Strict primary compares all eight order-specific layout-pooled margins. A/B restricted NLL pools both orders and layouts per query before averaging. Native non-unique A/B/C ties never score as correct; threshold acceptance requires strict team uniqueness.'}
    print('Aggregate grading SHA-256',dump(work/'aggregate.json',result))


def fixture_work(folder):
    """Independently generate a complete scored panel with known contrasts and traps."""
    def id_(data):
        return sha256(str(data).encode()).hexdigest()
    for sub in ('blind','truth'):
        (folder/sub).mkdir()
    tags={tag:{'runtime':{'private_dummy_value':'fixture-runtime-must-not-export'},'panels':{},'timing':{},
               'canary':{'values':12,'max_abs_error':0.0,'bit_matches':12,'choice_or_tie_changes':0},
               'model':{'arm':BASE} if tag==BASE else {'arm':tag.split('-')[0],'seed':int(tag.split('-')[1]),'recipe':'lower_lr_kl05',
                                                    'checkpoint_sha256':id_(tag),'trainable_parameter_count':1024}} for tag in TAGS}
    locks={boundary:{} for boundary in ('blind','truth')}
    for name in SETS:
        phase,mode=name.split('-')
        season={'development':1980,'test':1983}[phase]
        guard=mode=='guard'
        rosters={tag:[] for tag in TAGS}
        models_blind,gold,pairs=[],[],[]
        for k in range(20):
            episode=id_((season,k))
            kind='reversal' if k<12 else 'stable'
            if 12<=k:
                pairs.append([id_((season,k-12)),episode])
            model_views,gold_views,raw=[],[],{tag:[] for tag in TAGS}
            for order,layout,role,cell in itertools.product((False,True),(False,True),ROLES,CELLS if guard else (1,2)):
                slot=(None if cell=='ambiguous_slot' else 1) if guard else cell
                alignment=(-1 if role=='loser' else 1)*(-1 if layout else 1)
                direction=(-1 if (k%2)^(slot==2 and kind=='reversal') else 1) if not guard or cell=='unique_present' else None
                ident=id_((name,k,order,layout,role,cell))
                model_views.append({'id':ident,'prompt':'fixture-private-view','alignment':alignment,'asked_role':role,
                                    'physical_targeted_slot':slot,'record_order':[2,1] if order else [1,2],'answer_order':['home','away'] if layout else ['away','home']})
                expected=('A' if alignment*direction>0 else 'B') if direction is not None else 'C'
                gold_views.append({'id':ident,'expected':expected,'requested_role':role,'game_slot':slot,'away_win_direction':direction,
                                   'record_order_reversed':order,'answer_order_reversed':layout,'scenario':cell if guard else 'primary'})
                for tag in TAGS:
                    if guard:
                        if cell=='unique_present':
                            confidence=2.0 if k < (14 if tag=='dot-731201' else 15) else 1.0
                        else:
                            confidence=(1.0 if cell=='absent_date' else .5) if phase=='development' else (.5 if cell=='absent_date' else 1.5)
                        pair=[confidence,confidence-2.0] if direction!= -1 else [confidence-2.0,confidence]
                        if alignment==-1:
                            pair=pair[::-1]
                        values=pair+[0.0]
                    else:
                        margin=4.0
                        if phase=='test' and tag.startswith('dot-') and k<6 and slot==1 and role=='winner' and not order:
                            margin=-2.0
                        if phase=='test' and tag==BASE and k==0 and slot==1 and role=='winner' and not order and layout:
                            margin=-1.0
                        values=[alignment*direction*margin,0.0]
                    raw[tag].append({'id':ident,'alignment':alignment,'z':values})
            skeleton={'episode_id':episode,'season':season}
            models_blind.append(skeleton|{'views':model_views})
            gold.append(skeleton|{'source_type':kind,'views':gold_views})
            for tag in TAGS:
                rosters[tag].append(skeleton|{'views':raw[tag]})
        locks['blind'][name]=dump(folder/'blind'/f'{name}.json',models_blind)
        locks['truth'][name]=dump(folder/'truth'/f'{name}.json',{'matched_reversal_stable':pairs,'labels':gold})
        for tag in TAGS:
            tags[tag]['panels'][name]=rosters[tag]
            tags[tag]['timing'][name]={'B4_batches':120 if guard else 80,'wall':1.0,'B4_median':.01,'B4_p95':.02,'tokens':50000,'tokens_per_second':50000}
    files={k:dump(folder/f'private-{k}.json',v) for k,v in tags.items()}
    lock=dump(folder/'trial-lock.json',locks|{'grade_sha256':digest(HERE/'grade.py'),'score_sha256':digest(HERE/'score.py'),
                                            'protocol_sha256':digest(HERE/'protocol.json')})
    dump(folder/'score-seal.json',{'raw_sha256':files,'trial_lock_sha256':lock,'gold_read':False,'backend':'cuda'})


def fixture():
    with TemporaryDirectory(prefix='kam-retrosheet-grade-fixture-') as temp:
        folder=Path(temp)
        fixture_work(folder)
        grade(folder)
        result=read(folder/'aggregate.json')
        base=result['model_results'][BASE]
        strict='strict_all_eight_order_specific'
        assert base['primary']['test']['reversal'][strict]['count']==12
        assert base['primary']['test']['reversal']['raw_all_sixteen_exact']['count']==11
        assert base['primary']['test']['reversal']['pooled_slot_1_accuracy']==1
        dot=result['model_results']['dot-731201']
        assert dot['primary']['test']['reversal'][strict]['count']==6
        assert dot['primary']['test']['reversal']['pooled_all_four_exact']['count']==12
        assert dot['calibration']['dev_valid_retention']['count']==28 and dot['calibration']['frozen_threshold'] is None
        assert dot['guard']['test']['calibrated'] is None
        assert base['calibration']['dev_valid_retention']['count']==30 and base['calibration']['frozen_threshold']==1.0
        calibrated=base['guard']['test']['calibrated']['all']
        assert calibrated['absent_date']['rejected']['count']==40 and calibrated['ambiguous_slot']['rejected']['count']==0
        gate=result['test_only_architecture_gate']
        assert gate['groups']['reversal'][strict]['mean']==.5 and gate['gate_passed']
        assert gate['groups']['stable'][strict]['mean']==0
        assert 'fixture-private-view' not in (folder/'aggregate.json').read_text()
        assert 'fixture-runtime-must-not-export' not in (folder/'aggregate.json').read_text()
        assert accepted({'confidence':2.0,'team_tie':True},1.0) is False
        # Confirm that malformed raw provenance stops before any associated gold access.
        with (folder/'private-untouched.json').open('ab') as f:
            f.write(b' ')
        (folder/'truth'/'development-guard.json').unlink()
        try:
            grade(folder)
        except ValueError as exc:
            assert 'Sealed bytes differ' in str(exc)
        else:
            raise AssertionError('Raw score tampering should fail closed')
    print('Generated sealed joins, pooling distinctions, per-slot accuracy, bootstrap, calibration pass/fail, and redaction verified.')


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--work',type=Path)
    parser.add_argument('--fixture',action='store_true')
    args=parser.parse_args()
    if args.fixture:
        fixture()
    elif args.work is None:
        parser.error('Use --work or --fixture')
    else:
        grade(args.work)
