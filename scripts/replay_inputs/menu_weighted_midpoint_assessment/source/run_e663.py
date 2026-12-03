"""E663 keyless physical raw donor ray and exact binary-weighted midpoint."""

import argparse
import gc
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from time import monotonic

import numpy as np

import represented_e632 as geom
import represented_e663 as represented
import run_e632 as inherited
from engineering_e663 import APP_S, MAX_ZIP, WEIGHTED_MAX, basis_weights, call_plan

HERE=Path(__file__).resolve().parent
STUDY='kam-e663-bf16-weighted-midpoint-ray-v1'
PROTOCOL='ae56208bc7ca42a98fef61096c1472f28e2fc4bb8f6731e69283cb71991d4628'
REGISTRATION='4dc66c3a21e7f6b8c92412f90d84413ec6b13e8f7f6c8c73e1c291eb16589ab1'
E644_GRADE='56d992cbaf3534f5c0f78b0663a2eb3175f054b63531f8a276cd7f6319c51981'
E659_SAFE='8a8f81b01ae7130a585d3ec55e40a7aa507ed727e937c9f7cb8b4e0781a290bb'
E662_SAFE='086ac7721d5a8ea651b00a818edee65d22cf8d4a448006236facec46501ae6a7'
ACTIONS=tuple((band,t) for band in geom.POSITIONS for t in range(1,5))
ARMS=('baseline',*(f'{band}-{dose}' for band in geom.POSITIONS
                   for dose in ('quarter','half','three-quarters','unit')))
TIMING_FIELDS=('model_load_and_fixed_setup_s','actual_capture_and_plan_s',
               'max_complete_family_capture_and_plan_s','technical_replay_s',
               'worst_raw_b8_including_compact_s','worst_weighted_b8_including_materialization_and_compact_s')
CANARIES=(*inherited.CANARY_NAMES[:-1],'raw_edited_probe_rows','weighted_edited_probe_rows',
          'weighted_edited_repeat_rows')
need=represented.need


class Budget:
    def __init__(self,start):
        self.start=start
        self.fallback_bands=0

    def bound(self):
        need(monotonic()-self.start<APP_S,'physical-application-wall')

    def record_wide(self):
        self.fallback_bands+=1


class Calls:
    def __init__(self,role):
        self.role=role
        self.plan=call_plan(role,0 if role=='commissioning' else WEIGHTED_MAX)
        self.counts=dict.fromkeys(('capture_b8','technical_b8','raw_score_b8','weighted_score_b8'),0)
        self.admitted=None

    def take(self,category):
        slot=category+'_b8'
        need(slot in self.counts,'registered-forward-call-kind')
        if category in ('raw_score','weighted_score'):
            need(self.admitted is not None,'no-score-before-complete-support-plan')
        self.counts[slot]+=1
        need(self.counts[slot]<=self.plan[slot] and self.total()<=self.plan['hard_cap'],
             'fixed-b8-hard-cap-before-forward')

    def total(self):
        return sum(self.counts.values())

    def freeze(self,t):
        need(self.admitted is None and self.counts['raw_score_b8']==self.counts['weighted_score_b8']==0,
             'one-live-support-freeze-before-outcome')
        self.plan=call_plan(self.role,t if self.role=='assessment' else 0)
        self.admitted=t

    def verify(self,before_score=False):
        expected={k: (0 if before_score and k.endswith('score_b8') else self.plan[k]) for k in self.counts}
        need(self.admitted is not None and expected==self.counts,'complete-exact-b8-call-counts')


def projection(timing,weighted_projection_calls):
    need(tuple(sorted(timing))==tuple(sorted(TIMING_FIELDS))
         and all(type(v) is float and 0<v<APP_S and math.isfinite(v) for v in timing.values())
         and type(weighted_projection_calls) is int and 256<=weighted_projection_calls<=WEIGHTED_MAX,
         'exact-bounded-timing-inputs')
    setup,actual,max_family,tech,raw,weighted=(timing[k] for k in TIMING_FIELDS)
    need(max_family<=actual,'matching-complete-role-summed-time')
    return 1.25*(setup+max(actual,128*max_family)+tech+2304*raw+weighted_projection_calls*weighted)


class Physical(inherited.Physical):
    def __call__(self,family,layout,category,*,stock=False,observe=False,prepared=None,position=None,action=None,readout=True):
        if prepared is None:
            return super().__call__(family,layout,category,stock=stock,observe=observe,
                                    position=position,action=action,readout=readout)
        self.bound()
        self.calls.take(category)
        need(type(family) is int and 0<=family<len(self.families)
             and type(layout) is int and layout in (0,1) and not stock and not observe
             and type(prepared) is represented.Prepared and prepared.role==self.role
             and prepared.family==self.families[family],'admitted-exact-physical-target-and-role')
        inherited.no_hooks(self.model)
        host,issued=prepared.operands(layout,position,action)
        t=self.t
        ids=t.as_tensor(self.tokens[family,layout].copy(),dtype=t.long,device='cuda')
        need(tuple(ids.shape)==(geom.BATCH,geom.WIDTH),'fixed-uncached-b8-axes')
        tap=geom.BandTap(self.model,self.ops,position,self.ops.from_bits(host),self.ops.from_bits(issued))
        with tap:
            out=self.model.model(input_ids=ids,attention_mask=self.physical,position_ids=self.positions,use_cache=False)
        inherited.no_hooks(self.model)
        hidden=out.last_hidden_state
        need(self.ops.valid(hidden,geom.FULL_SHAPE),'finite-physical-hidden-state')
        result=None
        if readout:
            result=self.model.lm_head(hidden[:,geom.READOUT,:].contiguous())
            need(self.ops.valid(result,(geom.BATCH,geom.VOCAB)),'finite-original-vocabulary-readout')
        return result,None

    def compact_words(self,full,family,layout):
        values=self.compact(full,family,layout)
        bits=(values.view('<u4')>>16).astype('<u2')
        need(bits.shape==(8,2) and geom.finite_bf16(bits),'original-finite-two-code-bf16-word-bits')
        return bits


def capture(driver,planner,handles,strata,role,anchors,sync,tally):
    audit=represented.Audit()
    plans=[]
    summed=worst=noop=0.
    for f,(handle,stratum) in enumerate(zip(handles,strata,strict=True)):
        t0=monotonic()
        states=np.empty((2,*geom.FULL_SHAPE),dtype='<u2')
        for r in range(2):
            logits,state=driver(f,r,'capture',observe=True,readout=f<inherited.TECH_FAMILIES)
            need(type(state) is np.ndarray and state.shape==geom.FULL_SHAPE and geom.finite_bf16(state),
                 'complete-original-68-row-capture')
            states[r]=state
            if f<inherited.TECH_FAMILIES:
                need(np.array_equal(anchors[f,r],driver.words(logits)),'returning-none-original-full-logits')
                tally['capture_returning_none_rows']+=geom.BATCH
        sync()
        plan=planner.prepare(role,handle,stratum,states,audit)
        sync()
        dt=monotonic()-t0
        summed+=dt
        worst=max(worst,dt)
        plans.append(plan)
        if role=='assessment':
            remaining=geom.ROLES[role]-f-1
            need(audit.planned+2*remaining<=WEIGHTED_MAX,'exact-minimum-complete-weighted-support-cap')
        if f<inherited.TECH_FAMILIES:
            t0=monotonic()
            for r,p in np.ndindex(2,2):
                logits,_=driver(f,r,'technical',prepared=plan,position=geom.POSITIONS[p],action='same-world')
                need(np.array_equal(anchors[f,r],driver.words(logits)),'same-world-full-vocab-parity')
                tally['same_world_'+geom.POSITIONS[p]+'_rows']+=geom.BATCH
            sync()
            noop+=monotonic()-t0
    return plans,audit.seal(role),summed,worst,noop


def initial(driver,sync,tally):
    started=monotonic()
    anchors={}
    worst=0.
    for f in range(inherited.TECH_FAMILIES):
        for r in range(2):
            stock=driver.words(driver(f,r,'technical',stock=True)[0])
            stock_repeat=driver.words(driver(f,r,'technical',stock=True)[0])
            start=monotonic()
            base,_=driver(f,r,'technical')
            driver.compact_words(base,f,r)
            sync()
            worst=max(worst,monotonic()-start)
            bare=driver.words(base)
            repeated=driver.words(driver(f,r,'technical')[0])
            for key,left,right in (('stock_repeat_rows',stock,stock_repeat),('physical_repeat_rows',bare,repeated),
                                   ('stock_2d_vs_4d_rows',stock,bare)):
                need(np.array_equal(left,right),'initial-full-vocabulary-'+key)
                tally[key]+=geom.BATCH
            anchors[f,r]=bare
    sync()
    return anchors,monotonic()-started,worst


def edited_probes(driver,plans,anchors,sync,tally):
    started=monotonic()
    worst_raw=worst_weighted=0.
    seen=set()
    for f in range(inherited.TECH_FAMILIES):
        position,k=ACTIONS[f]
        for r in range(2):
            base=driver.words(driver(f,r,'technical')[0])
            need(np.array_equal(base,anchors[f,r]),'bit-identical-pristine-reload')
            tally['pristine_reload_rows']+=geom.BATCH
            kwargs={'prepared':plans[f],'position':position,'action':('raw',k)}
            sync()
            start=monotonic()
            logits,_=driver(f,r,'technical',**kwargs)
            driver.compact_words(logits,f,r)
            sync()
            worst_raw=max(worst_raw,monotonic()-start)
            tally['raw_edited_probe_rows']+=geom.BATCH
            seen.add((r,position,k))
            menu=plans[f].menus[r]
            kwargs={'prepared':plans[f],'position':geom.POSITIONS[r],'action':('weighted',menu.best_probe)}
            for rep in (0,1):
                sync()
                start=monotonic()
                logits,_=driver(f,r,'technical',**kwargs)
                driver.compact_words(logits,f,r)
                sync()
                worst_weighted=max(worst_weighted,monotonic()-start)
                full=driver.words(logits)
                if rep==0:
                    first=full
                    tally['weighted_edited_probe_rows']+=geom.BATCH
                else:
                    need(np.array_equal(first,full),'weighted-state-full-vocabulary-repeat')
                    tally['weighted_edited_repeat_rows']+=geom.BATCH
    need(seen=={(r,p,k) for r in range(2) for p,k in ACTIONS},'all-registered-raw-timing-geometry')
    return monotonic()-started,worst_raw,worst_weighted


def support_headers(plans):
    sizes=[]; exponents=[]; membership=[]
    for plan in plans:
        for menu in plan.menus:
            need(len(menu.members)==len(basis_weights(menu.members,menu.depth)),'canonical-dyadic-score-metadata')
            sizes.append(len(menu.members))
            exponents.append(menu.depth)
            membership.extend(menu.members)
    ptr=np.empty(len(sizes)+1,dtype='<i8')
    ptr[0]=0
    np.cumsum(sizes,out=ptr[1:])
    return ptr,np.array(exponents,dtype='<u2'),np.frombuffer(b''.join(membership),dtype='u1').reshape(-1,32)


def support_metadata_sha256(headers):
    digest=inherited.sha256(b'kam-e663-support-metadata-v1\n')
    for x in headers:
        digest.update(memoryview(x))
    return digest.hexdigest()


def score(driver,role,plans,admitted,metadata_pin):
    n=geom.ROLES[role]
    active=1 if role=='commissioning' else 9
    raw=np.empty((active,n,2,2,2,2,2),dtype='<u2')
    for x in range(active):
        for f in range(n):
            for r in range(2):
                kwargs={}
                if x:
                    position,k=ACTIONS[x-1]
                    kwargs={'prepared':plans[f],'position':position,'action':('raw',k)}
                logits,_=driver(f,r,'raw_score',**kwargs)
                raw[x,f,r]=driver.compact_words(logits,f,r).reshape(2,2,2,2)
    if role=='commissioning':
        return {'raw_words':raw}
    ptr,depth,member=support_headers(plans)
    need(support_metadata_sha256((ptr,depth,member))==metadata_pin,'retained-pre-output-support-metadata')
    need(ptr[-1]==admitted,'retained-approved-exact-support-count')
    values=np.empty((admitted,2,2,2,2),dtype='<u2')
    slot=0
    for f,plan in enumerate(plans):
        for r,menu in enumerate(plan.menus):
            for i in range(len(menu.members)):
                logits,_=driver(f,r,'weighted_score',prepared=plan,position=geom.POSITIONS[r],action=('weighted',i))
                values[slot]=driver.compact_words(logits,f,r).reshape(2,2,2,2)
                slot+=1
    need(slot==admitted,'complete-merged-stencil-scores')
    return {'raw_words':raw,'weighted_words':values,'support_indptr':ptr,
            'denominator_exponent':depth,'basis_membership':member}


def common_card(args,worker,runtime,commission):
    need(worker['source_sha256']==args.source_sha256 and worker['protocol_sha256']==PROTOCOL
         and worker['registration_sha256']==REGISTRATION and worker['e644_grade_sha256']==E644_GRADE
         and worker['commissioning_grade_sha256']==commission and worker['role']==args.role,
         'exact-source-and-parent-commitments')
    return {'study':STUDY,'role':args.role,'stage_sha256':args.stage_sha256,'source_sha256':args.source_sha256,
            'e663_protocol_sha256':PROTOCOL,'e663_registration_sha256':REGISTRATION,
            'e644_safe_assessment_sha256':E644_GRADE,'e659_generated_census_sha256':E659_SAFE,
            'e662_generated_census_sha256':E662_SAFE,'commissioning_grade_sha256':commission,
            'worker_sha256':args.worker_sha256,'prompt_sha256':worker['prompt_sha256'],
            'family_roster_sha256':worker['family_roster_sha256'],'families':geom.ROLES[args.role],
            'batch_size':geom.BATCH,'width':geom.WIDTH,'backend':inherited.BACKEND,'runtime':runtime,
            'model':list(inherited.MODEL),'keys_opened':False}


def technical_card(common,tally,dose,calls,timing,cap,peak,compiled,metadata_pin):
    n=geom.ROLES[common['role']]
    need(tally==dict.fromkeys(CANARIES,128),'complete-stock-raw-weighted-technical-checks')
    need(type(cap) is int and type(peak) is int and 0<peak<=cap<=inherited.NUMERIC['max_cuda_reserved_bytes'],
         'effective-capture-and-probe-mem-cap')
    projected=WEIGHTED_MAX if common['role']=='commissioning' else dose['merged_states']
    need(projected==WEIGHTED_MAX if common['role']=='commissioning' else projected==calls.admitted,
         'exact-geometry-capacity-commitment')
    need(inherited.pin(metadata_pin),'fixed-pre-output-support-metadata-sha256')
    return common|{'status':'technical-pass','arms':list(ARMS[:1] if common['role']=='commissioning' else ARMS),
                   'geometry':geom.GEOMETRY,'full_logit_canaries':tally,'cross_query_prefix_pairs':8*n,
                   'cross_layout_prefix_pairs':8*n,'all_host_issued_and_off_band_bits_checked':True,
                   'layer':geom.LAYER,'mask_sha256':geom.MASK_SHA256,'dose':dose,'call_plan':calls.plan,
                   'timing':timing,'weighted_projection_calls':projected,
                   'assessment_projected_seconds':projection(timing,projected),'effective_reserved_cap_bytes':cap,
                   'technical_peak_reserved_bytes':peak,'tf32':False,'full_vocab_or_hidden_archived':False,
                   'compiled_renderer':compiled,'support_metadata_sha256':metadata_pin}


def check_arrays(role,values,t):
    raw=values['raw_words']
    n=geom.ROLES[role]
    need(type(raw) is np.ndarray and raw.dtype==np.dtype('<u2')
         and raw.shape==(1 if role=='commissioning' else 9,n,2,2,2,2,2)
         and geom.finite_bf16(raw),'sealed-original-raw-bf16-array')
    if role=='commissioning':
        need(set(values)=={'raw_words'},'commissioning-no-edited-score-packet')
        return
    need(set(values)=={'raw_words','weighted_words','support_indptr','denominator_exponent','basis_membership'},
         'one-exact-assessment-score-packet-schema')
    w,ptr,bits,member=(values[k] for k in ('weighted_words','support_indptr','denominator_exponent','basis_membership'))
    need(w.dtype==np.dtype('<u2') and w.shape==(t,2,2,2,2) and geom.finite_bf16(w)
         and ptr.dtype==np.dtype('<i8') and ptr.shape==(2*n+1,) and (ptr[0],ptr[-1])==(0,t)
         and np.all(np.diff(ptr)>0) and bits.dtype==np.dtype('<u2') and bits.shape==(2*n,)
         and member.dtype==np.dtype('u1') and member.shape==(t,32),'complete-ragged-weighted-bf16-support')
    for k,depth in enumerate(bits):
        basis_weights(tuple(x.tobytes() for x in member[ptr[k]:ptr[k+1]]),int(depth))


def publish(args,common,tech_sha,values,calls,elapsed,peak):
    check_arrays(args.role,values,calls.admitted)
    out=io.BytesIO()
    np.savez(out,**values)
    raw=out.getvalue()
    need(0<len(raw)<=MAX_ZIP and math.isfinite(elapsed) and 0<elapsed<APP_S,'bounded-compact-egress-and-application')
    compact={'file':'compact.private.npz','bytes':len(raw),'sha256':inherited.sha256(raw).hexdigest(),
             'arrays':{key:{'dtype':item.dtype.str if item.dtype.itemsize>1 else 'u1',
                            'shape':list(item.shape)} for key,item in values.items()}}
    here=common|{'status':'complete-keyless-compact-score','technical_sha256':tech_sha,
                 'arms':list(ARMS[:1] if args.role=='commissioning' else ARMS),'axes':inherited.AXES,
                 'compact':compact,'candidate_column_order':'ascending-token-id',
                 'raw_score_calls':calls.counts['raw_score_b8'],'weighted_score_calls':calls.counts['weighted_score_b8'],
                 'total_b8_calls':calls.total(),'elapsed_seconds':elapsed,'peak_reserved_bytes':peak,
                 'full_vocab_or_hidden_archived':False}
    with tempfile.TemporaryDirectory(dir=args.output,prefix='.e663-compact-') as directory:
        root=Path(directory)
        need(inherited.write(root/'compact.private.npz',raw)==compact['sha256'],'durable-exact-compact-packet')
        pin=inherited.write(root/'score.safe.json',inherited.wire(here))
        data=args.output/'compact.private.npz'
        os.link(root/'compact.private.npz',data,follow_symlinks=False)
        try:
            os.link(root/'score.safe.json',args.output/'score.safe.json',follow_symlinks=False)
        except OSError:
            data.unlink()
            raise
    return pin


def compiler_library(folder):
    cc=shutil.which('c++')
    need(cc is not None and Path(cc).is_absolute(),'registered-local-cxx-toolchain')
    target=folder/'libstates_e663.so'
    flags=['-std=c++17','-O3','-Wall','-Wextra','-Werror','-fPIC','-shared']
    info=subprocess.run([cc,'--version'],capture_output=True,timeout=8,check=True).stdout
    need(0<len(info)<4096,'bounded-compiler-banner')
    version=info.decode('ascii').splitlines()[0]
    need(1<=len(version)<=200 and version.isprintable(),'exact-compiler-banner')
    subprocess.run([cc,*flags,str(HERE/'states_e663.cc'),'-o',str(target)],capture_output=True,timeout=30,check=True)
    binary=target.read_bytes()
    need(0<len(binary)<4*1024*1024,'bounded-pinned-source-compiled-library')
    return target,{'compiler':version,'library_sha256':inherited.sha256(binary).hexdigest()}


def physical_run(args,worker,engine,tokens,menus,handles,strata,commission,begun,progress):
    import torch

    need(os.environ.get('HF_HUB_OFFLINE')=='1' and os.environ.get('TRANSFORMERS_OFFLINE')=='1'
         and not os.environ.get('SLURM_ARRAY_TASK_ID') and torch.cuda.is_available()
         and torch.cuda.device_count()==1 and torch.cuda.current_device()==0,'offline-pinned-single-cuda-device')
    fixed=monotonic()
    runtime,identity,load_model,cast=engine.gpu_runtime(args,inherited.NUMERIC,torch)
    need(runtime==inherited.RUNTIME and identity==inherited.MODEL,'exact-inherited-stock-model-runtime')
    torch.cuda.reset_peak_memory_stats()
    calls=Calls(args.role)
    tally=dict.fromkeys(CANARIES,0)

    def bound():
        return engine.bound(torch,begun,inherited.NUMERIC)

    def load():
        bound()
        model,tokenizer=load_model(args.model)
        del tokenizer
        engine.assert_model(torch,model,torch.bfloat16)
        inherited.no_hooks(model)
        drv=Physical(torch,model,tokens,menus,handles,args.role,calls,bound)
        torch.cuda.synchronize()
        bound()
        return model,drv

    with tempfile.TemporaryDirectory(dir=args.output,prefix='.e663-compile-') as folder:
        library,compiled=compiler_library(Path(folder))
        planner=represented.Worker(library,Budget(begun))
        progress.update(phase='stock-technical-and-capture',model_attempted=True)
        model,driver=load()
        setup=monotonic()-fixed
        with engine.forced_math(torch,cast):
            anchors,stock_clock,stock_worst=initial(driver,torch.cuda.synchronize,tally)
            plans,dose,actual,worst,noop=capture(
                driver,planner,handles,strata,args.role,anchors,torch.cuda.synchronize,tally)
        progress.update(phase='complete-support-budget',complete_dose_engagement=dose['engagement'],
                        complete_weighted_support_calls=dose['merged_states'])
        calls.freeze(dose['merged_states'])
        inherited.no_hooks(model)
        del model,driver
        reload_start=monotonic()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        model,driver=load()
        setup+=monotonic()-reload_start
        common=common_card(args,worker,runtime,commission)
        progress['phase']='repeated-weighted-physical-canaries'
        with engine.forced_math(torch,cast):
            edited,raw_worst,wgt_worst=edited_probes(driver,plans,anchors,torch.cuda.synchronize,tally)
            del anchors
            calls.verify(before_score=True)
            timing=dict(zip(TIMING_FIELDS,(setup,actual,worst,stock_clock+noop+edited,
                                          max(stock_worst,raw_worst),wgt_worst),strict=True))
            header=support_headers(plans)
            metadata_pin=support_metadata_sha256(header)
            del header
            tech=technical_card(common,tally,dose,calls,timing,bound(),int(torch.cuda.max_memory_reserved()),compiled,
                                metadata_pin)
            progress.update(assessment_projected_seconds=tech['assessment_projected_seconds'])
            need(tech['assessment_projected_seconds']<APP_S,'strict-live-reserved-time-before-scoring')
            # Commissioning has no edits or role-weighted score, though it carries complete support geometry.
            tech_pin=inherited.write(args.output/'technical.safe.json',inherited.wire(tech))
            progress.update(phase='bounded-exact-compact-role-scoring',technical_sha256=tech_pin)
            out=score(driver,args.role,plans,calls.admitted,metadata_pin)
        torch.cuda.synchronize()
        engine.assert_model(torch,model,torch.bfloat16)
        inherited.no_hooks(model)
        bound()
        calls.verify()
        progress['phase']='sealed-complete-score'
        return publish(args,common,tech_pin,out,calls,monotonic()-begun,int(torch.cuda.max_memory_reserved()))


def validate_parent(path):
    value=json.loads(inherited.read(path,E644_GRADE,262144))
    need(value.get('study')=='kam-e642-menu-equal-dose-v1' and value.get('role')=='assessment'
         and value.get('complete') is True and value.get('stock_pass') is True
         and value.get('match_engagement_passed') is True and value.get('classification')=='below-one-logit'
         and value.get('keys_stayed_local') is True and value.get('row_scores_or_targets_emitted') is False,
         'exact-e644-safe-parent-scope')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--role',required=True,choices=geom.ROLES)
    for name in ('worker','e568-source','e500','parent','e644-safe','model','output'):
        p.add_argument('--'+name,required=True,type=Path)
    for name in ('stage-sha256','source-sha256','worker-sha256'):
        p.add_argument('--'+name,required=True)
    p.add_argument('--commissioning-grade',type=Path)
    p.add_argument('--commissioning-grade-sha256')
    args=p.parse_args()
    begun=monotonic()
    need(args.output.is_absolute() and args.output.parent.resolve(strict=True)==args.output.parent,
         'fresh-canonical-output-location')
    args.output.mkdir(mode=0o700)
    progress={'phase':'role-source-and-stage-custody','model_attempted':False}
    try:
        names=inherited.manifest(HERE.parent,'E663_STAGE.sha256',args.stage_sha256,nested=True)
        necessary={'source/run_e663.py','source/represented_e663.py','source/states_e663.cc',
                   'source/fixture_physical_e663.py','source/renderer_e659.cc','source/renderer_e659.py',
                   'source/cubature_e662.cc','source/cubature_e662.py','source/ray_bf16_e655.py',
                   'source/engineering_e663.py','source/represented_e632.py','source/run_e632.py',
                   'source/E663_PHYSICAL.sha256','source/E663_SOURCE.sha256','source/source_e663.py'}
        need(necessary<=names.keys() and names['source/E663_SOURCE.sha256']==args.source_sha256,
             'complete-immutable-assembled-stage')
        physical_names=inherited.manifest(HERE,'E663_PHYSICAL.sha256',names['source/E663_PHYSICAL.sha256'])
        need(all(names.get('source/'+short)==stamp for short,stamp in physical_names.items()
                 if short.endswith(('.py','.cc'))),'identical-physical-source-manifest')
        inherited.read(HERE/'PROSPECTIVE_E663.md',PROTOCOL,32768)
        inherited.read(HERE/'REGISTRATION_E663.json',REGISTRATION,4096)
        validate_parent(args.e644_safe)
        import source_e663 as source

        need(source.stage(args.source_sha256)==args.source_sha256 and source.PROTOCOL==PROTOCOL
             and source.REGISTRATION==REGISTRATION and source.E644_GRADE==E644_GRADE,
             'exact-independent-source-authority')
        commission=source.scope_gate(args.role,stage_sha256=args.stage_sha256,source_sha256=args.source_sha256,
                                     commissioning_grade=args.commissioning_grade,
                                     commissioning_grade_sha256=args.commissioning_grade_sha256)
        worker,rows=source.load_worker(args.worker,args.worker_sha256,stage_sha256=args.stage_sha256,
                                       role=args.role,commissioning_grade_sha256=commission)
        common_card(args,worker,inherited.RUNTIME,commission)
        tokens,menus,handles=inherited.numeric_rows(rows,args.role,worker)
        expected,strata=represented.source_roster(args.role)
        need(expected==handles,'exact-ordered-family-and-blind-stratum-draw')
        engine=inherited.runtime_source(args.e568_source)
        print(physical_run(args,worker,engine,tokens,menus,handles,strata,commission,begun,progress))
    except Exception as exc:
        reason=str(exc)
        if re.fullmatch(r'e(?:500|568|632|659|663)-[a-z0-9_-]+',reason) is None:
            reason='typed-runtime-or-input-stop'
        inherited.write(args.output/'stopped.safe.json',inherited.wire({
            'study':STUDY,'status':'stopped','stage_sha256':args.stage_sha256,'role':args.role,
            'keys_opened':False,'exception_type':type(exc).__name__,'reason':reason,**progress}))
        raise SystemExit('e663-stopped-see-aggregate-receipt') from None


if __name__=='__main__':
    main()
