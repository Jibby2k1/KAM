"""Actual tiny Llama plus frozen adapter code on generated adversarial masks and slots."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from common import HERE, digest, key, plan, require, write
from geometry import Decoder, mask, raw_equal
from grade_e220 import candidate_decision, normalize_scores, select_calibration
from kam_pretrained_adapters import AdapterStack, ResidualAdapter
from reader_e220 import generated_canary, make_batch, score_batch, synthetic
from source_e220 import verify_release


class TinyStack(AdapterStack):
    def __init__(self, model, arm):
        super().__init__(model,'pretrained')
        if arm=='pretrained':
            return
        self.active=True
        for j,layer in enumerate(model.model.layers):
            adapter=ResidualAdapter(model.config.hidden_size,arm,772+j)
            with torch.no_grad():
                adapter.up.weight.normal_(std=.022)
            self.modules.append(adapter)
            self.handles.append(layer.register_forward_hook(self.hook(adapter)))
        self.modules.eval().bfloat16()


def actual_hooks(reader,carrier,width,pad,ids,exposure,arm):
    core=reader.model.model
    template=make_batch(torch,carrier,width,pad,'cpu',exposure,ids[0])
    seen=[]
    adapters=[]
    handles=[]
    expect=mask(torch,template.local_keys)
    def hook(_,args,kw):
        require(torch.equal(kw['position_ids'],template.positions) and torch.equal(kw['attention_mask'],expect),
                'actual decoder mask or absolute coordinates differ')
        seen.append(True)
    def dot_input(d,args):
        if arm=='dot':
            require(torch.equal(d.mask,template.local_keys) and not d.cache_enabled,
                    'dot adapter consumed a hidden key or enabled cache')
            adapters.append(True)
    try:
        for layer in core.layers:
            handles.append(layer.register_forward_pre_hook(hook,with_kwargs=True))
        for adapter in reader.stack.modules:
            handles.append(adapter.register_forward_pre_hook(dot_input))
        value=score_batch(reader,carrier,width,pad,ids,exposure,device='cpu')
    finally:
        for h in handles:
            h.remove()
    require(len(seen)==len(core.layers) and len(adapters)==(len(reader.stack.modules) if arm=='dot' else 0),
            'registered tiny causal layer or dot-adapter probe did not run')
    return value,len(seen),len(adapters)


def numeric_fixture(cfg):
    medium=[[10,6],[0,0],[7,8],[2,3],[3,6],[8,10],[8,7],[0,1]]
    reversed_labels=[[8,12],[1,1],[8,7],[4,3],[5,2],[8,6],[7,8],[1,0]]
    m=normalize_scores([medium,reversed_labels])
    require(m==[4.0,0.0,-1.0,-1.0,-3.0,-2.0,1.0,-1.0],'label-mirror orientation or normalized score failed')
    require(normalize_scores([[[a+7,b+7] for a,b in medium],[[a-45,b-45] for a,b in reversed_labels]])==m,
            'vocabulary context shift changed normalized score')
    codes=list('ABCDEFGH')
    require(candidate_decision(codes,m,2.9)==('A',False,3.0) and candidate_decision(codes,m,3)==(None,False,3.0),
            'strict confidence boundary failed')
    require(candidate_decision(codes,m,'never')[0] is None and candidate_decision(codes,[1]*8,0)==(None,True,0.0),
            'always abstain or exact tied ranking failed')
    require(candidate_decision(codes[::-1],m[::-1],2.9)==('A',False,3.0),
            'candidate decision depends on answer slot')
    require(normalize_scores([[[9,1]]*8,[[9,1]]*8])==[0.]*8,
            'no-cue static letter preference survived mirrored label meanings')
    zero=[({'once':{'joint_exact_pair':0}},None) for _ in cfg['threshold_grid']]
    require(select_calibration(zero,cfg)[0]=='never','zero utility did not get the conservative edge')
    zero[2]=zero[3]=({'once':{'joint_exact_pair':2}},None)
    require(select_calibration(zero,cfg)[0]==cfg['threshold_grid'][3],'equal utility did not select larger threshold')
    return True


def release_fixture(cfg):
    def payload(t,go):
        names=[key(arm) for arm in cfg['checkpoints']]
        pairs=cfg['cases_per_role']
        return {'study':cfg['study'],'role':'calibration','release_held':go,
                'protocol_sha256':digest(HERE/'PROTOCOL_E220.md'),'plan_sha256':digest(HERE/'plan.json'),
                'geometry_lock_sha256':cfg['geometry_lock_sha256'],
                'scorer_opened_after_all_seals':True,'held_model_scores_opened':False,'source_receipt_sha256':'f'*64,
                'thresholds':dict.fromkeys(names,t),'sealed_checkpoint_scores':{
                    a:{'terminal_sha256':f'{i:064x}','scores_sha256':f'{i+7:064x}'} for i,a in enumerate(names)},
                'calibration_primary_selected':{a:{'once':{'pairs':pairs,'joint_exact_pair':int(go),
                    'known_exact_owner':int(go),'absent_abstain':pairs}} for a in names}}
    with TemporaryDirectory() as scratch:
        yes=Path(scratch)/'release.json'
        good=write(yes,payload(1,True))
        require(verify_release(yes,good,cfg)['release_held'],'generated positive decision was rejected')
        no=Path(scratch)/'blocked.json'
        blocked=write(no,payload('never',False))
        for file,pin in ((yes,'0'*64),(no,blocked)):
            try:
                verify_release(file,pin,cfg)
            except ValueError:
                continue
            raise ValueError('tampered or zero-competence generated release passed')
    return True


def fixture(out):
    torch.manual_seed(563)
    torch.set_num_threads(1)
    config=LlamaConfig(vocab_size=160,hidden_size=32,intermediate_size=64,num_hidden_layers=3,
                      num_attention_heads=4,num_key_value_heads=2,pad_token_id=0)
    config._attn_implementation='sdpa'
    model=LlamaForCausalLM(config).eval().bfloat16()
    precision=lambda: torch.autocast('cpu',dtype=torch.bfloat16)
    cfg=plan()
    controls={}
    for arm in ('pretrained','kam','dot'):
        stack=TinyStack(model,arm)
        reader=Decoder(torch,model,stack,precision)
        try:
            current=generated_canary(reader,0,[145,146],cfg,'cpu')
            width=min(cfg['bucket_ceilings'])
            carrier=synthetic(width,cfg['canary']['seed'])
            direct, c1, d1=actual_hooks(reader,carrier,width,0,[145,146],1,arm)
            _,c2,d2=actual_hooks(reader,carrier,width,0,[145,146],2,arm)
            rev=score_batch(reader,carrier[::-1],width,0,[145,146],1,device='cpu')
            require(raw_equal(torch,direct,rev.flip(0)),'fixed B8 candidate row reorder changes its score')
            current.update(actual_layer_hooks_validated=c1+c2,actual_dot_hooks_validated=d1+d2,raw_b8_candidate_permutation_exact=True)
            controls[arm]=current
        finally:
            stack.close()
    print(write(out,{'passed':True,'all_three_adapter_paths_exact_hidden_mutation':True,'controls':controls,
                     'adversarial_score_fixture':numeric_fixture(cfg),'strict_release_and_tamper_fixture':release_fixture(cfg),
                     'source_case_data_seen':False,
                     'model_assets_loaded':False,'torch_fixture_cpu_version':torch.__version__},sync=True))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    fixture(p.parse_args().out)
