"""Run one matched Social IQa reader after the exact generated numerical and resource gate."""
from argparse import ArgumentParser
from collections import defaultdict
from importlib import import_module
from itertools import combinations
from pathlib import Path
import json
import os
import sys
from time import monotonic

from common_e350 import (CONT, DESIGN, SOURCE, STUDY, auth_wire, batches, capability, check_design,
                         check_receipt, coordinates, positive)
from source_boundary import require


RECEIPT_PIN='aea808112ecb531302d9eb19111c1bee142943268608d98fcdac3683e7863499'


def piqa_mode(which):
    return 'hide-goal' if which=='hide-context' else which


def reader_class(parent):
    class ThreeChoices(parent.Reader):
        def scores(self,rows,width,mode,**options):
            return super().scores(rows,width,piqa_mode(mode),**options)

        def check_scores(self,values,mode):
            torch=self.torch
            if len(values)!=8 or any(v.dtype!=torch.float32 or v.ndim!=1 or v.numel()==0 for v in values):
                return False
            if mode in CONT:
                both=torch.cat(values)
                return bool((torch.isfinite(both)&(both<=0)).all())
            return all(v.numel()==3 for v in values) and bool(torch.isfinite(torch.stack(values)).all())

        def row_scores(self,values,mode):
            return super().row_scores(values,piqa_mode(mode))

        def decisions(self,values,rows,mode):
            cooked=self.row_scores(values,mode)
            if mode in CONT:
                scores=[(s,s/n,s/r['chars']) for (s,n),r in zip(cooked,rows,strict=True)]
                arrays=zip(*scores)
            else:
                arrays=cooked
            return tuple((a>b)-(a<b) for seq in arrays for a,b in combinations(seq,2))

    return ThreeChoices


def admission(reader,parent,config,start,memory):
    cells=[]
    letters=config['letter_token_ids'][:2]
    for row in config['physical_geometry']:
        if row['batches']==0:
            continue
        parent.guard(start,memory)
        mode,width,span=row['mode'],row['width'],row['maximum_solution_span']
        fixture=parent.generated_batch(piqa_mode(mode),width,span,letters)
        checks,delta=reader.generated_checks(fixture,width,mode,letters)
        reader.timed(fixture,width,mode)
        seconds=[reader.timed(fixture,width,mode)[1] for _ in range(2)]
        cells.append({'mode':mode,'width':width,'batches':row['batches'],'generated_checks':checks,
                      'reference_max_delta':delta,'seconds':seconds})
    setup=monotonic()-start
    estimate=setup+1.30*sum((r['batches']+1)*max(r['seconds']) for r in cells)+60.
    peak=memory()
    passed=(parent.good_memory(peak) and 0<setup<estimate<=parent.PROJECTION_MAX and bool(cells) and all(
        parent.number(r['reference_max_delta']) and 0<=r['reference_max_delta']<=.125 and
        r['generated_checks'].keys()==set(parent.CHECKS) and all(r['generated_checks'].values()) and
        all(positive(t) for t in r['seconds']) for r in cells))
    return {'setup_s':setup,'projected_s':estimate,'memory':peak,'passed':passed,'cells':cells,
            'native_wire_opened_before_admission':False}


def inference(reader,parent,wire,receipt,start,memory):
    output={}
    clocks=defaultdict(list)
    for mode,width,real,physical in batches(wire):
        parent.guard(start,memory)
        group=mode,width
        values,elapsed,tensors=reader.timed(physical,width,mode)
        if not clocks[group]:
            repeated,_seconds,again=reader.timed(physical,width,mode)
            require(values==repeated and reader.exact(tensors,again),'native_first_batch_repeat_changed')
        require(positive(elapsed),'bad_native_synchronized_batch_clock')
        clocks[group].append(elapsed)
        for row,score in zip(real,values):
            key=(row['ordinal'],mode,row['solution'])
            result={'ordinal':key[0],'mode':mode,'solution':key[2]}
            if mode in CONT:
                result.update(logprob_sum=score[0],target_tokens=score[1],chars=row['chars'])
            else:
                result.update(logits=score)
            require(key not in output,'duplicated_native_score_identity')
            output[key]=result
    expected=coordinates()
    require(output.keys()==set(expected),'incomplete_native_Social_IQa_score_roster')
    ordered=[]
    for row in receipt['physical_geometry']:
        if row['batches']:
            mode,width=row['mode'],row['width']
            times=clocks[(mode,width)]
            require(len(times)==row['batches'],'native_Social_IQa_clock_census_drift')
            ordered.append({'mode':mode,'width':width,'seconds':times,'first_native_batch_repeat_exact':True})
    return [output[k] for k in expected],ordered


def run(args,out):
    start=monotonic()
    check_design()
    piqa=capability(args.piqa)
    reader_parent=import_module('read_e346')
    require(Path(reader_parent.__file__).resolve().parent==piqa,'numeric_reference_reader_shadowed')
    e334=reader_parent.source_root(args.e334)
    sys.path.insert(0,str(e334))
    base=import_module('common_e334')
    require(Path(base.__file__).resolve().parent==e334,'checkpoint_source_verifier_shadowed')
    common,engine,load,adapters=base.load_parent(args.e314)
    import torch

    cfg=common.plan()
    engine.require_runtime(cfg,torch)
    slots=base.assigned(cfg)
    require(type(args.slot) is int and 0<=args.slot<len(slots),'requested_Social_IQa_reader_slot_unregistered')
    model_key=common.model_key(slots[args.slot])
    pins=common.pins(cfg)
    base.verify_tokenizer(args.model/'model',cfg['tokenizer_files'])
    require({p.name for p in args.blind.iterdir()}=={'reader-receipt.json','blind-wire.json'},
            'unexpected_native_compute_inputs')
    receipt=check_receipt(base.decode(base.private_read(args.blind/'reader-receipt.json',64000,RECEIPT_PIN)),base)
    binding={'study':STUDY,'protocol_sha256':DESIGN,'source_receipt_sha256':SOURCE,
             'reader_receipt_sha256':RECEIPT_PIN,'slot':args.slot,'model_key':model_key}
    model,tok,stack,actual=load.load_checkpoint(args.model,*slots[args.slot])
    try:
        engine.authenticate_loaded(cfg,model,tok,actual,pins[model_key])
        reader=reader_class(reader_parent)(model,stack,tok,torch,adapters.mixed_precision,receipt['letter_token_ids'],base)
        memory=lambda:engine.memory(torch)
        torch.cuda.reset_peak_memory_stats()
        gate=admission(reader,reader_parent,receipt,start,memory)
        admit_pin=base.write_owner(out/'admission.json',{**binding,**gate})
        if not gate['passed']:
            base.write_owner(out/'terminal.json',{**binding,'status':'generated-admission-stop','responses':0,
                             'admission_sha256':admit_pin,'predictions_sha256':None,'gold_accessed':False})
            return 2
        wire=auth_wire(base.decode(base.private_read(args.blind/'blind-wire.json',64*1024*1024,
                                                   receipt['blind_wire_sha256'])),receipt,tok)
        rows,clock=inference(reader,reader_parent,wire,receipt,start,memory)
        reader_parent.guard(start,memory)
        body={**binding,'status':'complete','admission_sha256':admit_pin,'rows':rows,
              'source_wire_sha256':receipt['blind_wire_sha256'],'letter_token_ids':receipt['letter_token_ids'],
              'base_checkpoint_registry_sha256':base.CHECKPOINT_REGISTRY_PIN,'adapter_sha256':actual['adapter_sha256'],
              'model_fingerprints_sha256':base.sha(actual['model_fingerprints'].encode()),'memory':memory(),
              'application_s':monotonic()-start,'width_timing':clock}
        score=base.write_owner(out/'predictions.json',body)
        reader_parent.guard(start,memory)
        base.write_owner(out/'terminal.json',{**binding,'status':'complete','responses':len(rows),
                         'admission_sha256':admit_pin,'predictions_sha256':score,'gold_accessed':False})
        print(json.dumps({'slot':args.slot,'status':'complete','responses':len(rows)}),flush=True)
        return 0
    finally:
        stack.close()


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    for name in ('piqa','e334','e314','model','blind','work'):
        cli.add_argument('--'+name,type=Path,required=True)
    cli.add_argument('--slot',type=int,required=True)
    args=cli.parse_args()
    os.umask(0o077)
    out=args.work/f'run-{args.slot:02d}'
    out.mkdir(mode=0o700)
    raise SystemExit(run(args,out))
