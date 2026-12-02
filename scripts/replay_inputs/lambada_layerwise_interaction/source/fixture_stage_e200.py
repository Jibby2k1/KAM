"""Exercise the actual BF16 reader on generated Llama and the separate grader gate."""
from argparse import ArgumentParser
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from common import digest, key, read, require, write
from crossover import Decoder, MODES
from decomposition import ANCHORS, CENTERS, FIELDS, FLAGS, suite
from distal_geometry import build
from probe import full_fixture_rows
from legacy_runner import projection
from run_decomposition import locked
import grade_decomposition as grade


def tiny_decoder(lock):
    import torch
    from generated_fixture import TinyCpuStack
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(200617)
    torch.set_num_threads(1)
    config=LlamaConfig(vocab_size=160,hidden_size=32,intermediate_size=64,num_hidden_layers=4,
                       num_attention_heads=4,num_key_value_heads=2,pad_token_id=0)
    config._attn_implementation='sdpa'
    model=LlamaForCausalLM(config).eval().to(dtype=torch.bfloat16)
    batch=build(torch,full_fixture_rows(200618),64,0,'cpu')
    result={}
    for arm in ('pretrained','dot','kam'):
        stack=TinyCpuStack(model,arm)
        try:
            reader=Decoder(torch,model,stack,lambda:torch.autocast("cpu",dtype=torch.bfloat16))
            reductions,blind,checks=suite(reader,batch,lock)
            require(all(reductions[m]==reader.evaluate(batch,m) for m in MODES),
                    'identical fixture BF16 logits did not preserve E190 exact FP32 arithmetic')
            require(reader.logits(batch,'full').dtype==torch.bfloat16,'actual generated model was not BF16')
            grade.numerical(checks,lock)
            shape=list(zip(batch.contexts,batch.counts,strict=True))
            grade.check_rows([dict(r,id=i) for i,r in enumerate(blind)],shape,lock)
            result[arm]={'modes':len(MODES),'original_arithmetic_exact':True,'numeric_checks':checks}
        finally:
            stack.close()
    return result


def tiny_score(v):
    return {'id':0,'context_tokens':50,'target_tokens':1,'word_nll':v,'greedy_tokens':0,'greedy_word':0}


def scorer_gate(cfg,lock,source,models):
    now={m:[tiny_score(3.)] for m in MODES}
    then={m:[tiny_score(3.)] for m in MODES}
    then[MODES[-1]][0]['word_nll']=4.
    with TemporaryDirectory(prefix='e200-gate-fixture-') as d:
        root=Path(d)
        output=root/'aggregate.json'
        args=SimpleNamespace(historical_run=root/'original',run=root/'new',roles=root/'forbidden-roles',seal='f'*64)
        with patch.object(grade,'locked',return_value=(cfg,lock,{**source,'target_tokens':1,
                               'target_token_histogram':{'1':1}},None,models)), \
             patch.object(grade,'e190_records',return_value=({grade.UNT:then},[(50,1)])), \
             patch.object(grade,'authenticate',return_value={grade.UNT:{'by_mode':now}}), \
             patch.object(grade,'checked',side_effect=AssertionError('scorer role map opened before matching original')):
            try:
                with redirect_stdout(StringIO()):
                    grade.grade(args,output)
            except SystemExit as error:
                stopped=error.code==2
            else:
                stopped=False
        result=read(output)
        require(stopped and result['status']=='stop-original-parity' and result['roles_opened'] is False
                and result['original_e190_all_arm_exact_parity']['per_checkpoint_mode'][grade.UNT][MODES[-1]]['mismatched_rows']==1,
                'nonidentical original arithmetic did not stop before role access')
    then[MODES[-1]][0]['word_nll']=3.
    require(grade.exact_parity({grade.UNT:{'by_mode':now}},{grade.UNT:then})['exact'],
            'exact historical row identity rejected')
    return True


def orientation(lock):
    def marked(n):
        return {k:[(float(n) if k=='residual_rms' else 4. if k=='residual_linf' else 0.)
                      if k not in FLAGS else False] for k in FIELDS}
    row={'target_tokens':1,
        'centers':{c:{a:marked(2*Ci+Ai) for Ai,a in enumerate(ANCHORS)} for Ci,c in enumerate(CENTERS)}}
    case={'blind':[row],'by_mode':{m:[tiny_score(4.)] for m in MODES}}
    oriented,_=grade.orient(case,{'0':{'target_center':'b','target_neighbors':'a'}},lock)
    require(oriented['true_center'][0]['residual_rms']==[3.] and
            oriented['sham_center'][0]['residual_rms']==[1.],
            'joint-source roles did not select the opposing diagonal and correct physical center')
    return True


def inference_formula(cfg,lock):
    counts=np.asarray([1,2,1,2])
    arrays={}
    for assignment in cfg['checkpoints']:
        seed,_,arm=assignment
        direct=np.zeros((4,2,4))
        bump=.01*(1+lock['seed_order'].index(seed)) if arm=='kam' else 0.
        for c in range(2):
            residual=np.asarray([.01,.01,.01,.01] if c==0 else [-.1,.1,-.1,.1])+bump
            direct[:,c,0]=counts*residual
            direct[:,c,2]=counts*residual
            direct[:,c,3]=counts*np.abs(residual)
        arrays[key(assignment)]=direct
    report=grade.statistics(arrays,counts,lock)
    q=report['untouched_practical_residual_nll_check_by_center']
    require(q['true_center']['approximate_mean_nll_sufficiency_on_frozen_panel'] and
            not q['sham_center']['approximate_mean_nll_sufficiency_on_frozen_panel']
            and abs(q['sham_center']['mean_absolute_point']-.1)<1e-15,
            'same-roster practical signed and absolute NLL checks differ')
    eff=report['matched_kam_minus_dot_interaction_intervals']
    require(all(abs(eff[c]['token']['residual']['point']-.02)<1e-15 and
                abs(eff[c]['word']['residual']['point']-.03)<1e-15 for c in grade.CENTER_ROLES),
            'paired seed/source or separate word/token denominator formula differs')
    return True


def main(output):
    cfg,lock,source,_,models=locked()
    tiny=tiny_decoder(lock)
    guarded=scorer_gate(cfg,lock,source,models)
    oriented=orientation(lock)
    stats=inference_formula(cfg,lock)
    limits=lock['limits']
    shapes=source['width_buckets']
    times={str(x['ceiling']):{'full_ten_mode_two_center_suite':[2.,3.]} for x in shapes}
    info={'load_s':2.,'unload_s':1.,'flush_s':1.,'seconds_by_shape_mode':times,
          'peak':{'allocated':10,'reserved':20}}
    synthetic={key(c):info for c in cfg['checkpoints']}
    admit=projection(synthetic,30.,shapes,limits,len(synthetic))
    expect=30+1.2*7*(4+3*source['b8_batches_per_mode'])+120
    require(admit['go'] and abs(admit['projected_all_in_s']-expect)<1e-12
            and not projection(synthetic,1600.,shapes,limits,len(synthetic))['go'],
            'complete-suite B8 budget accounting differs or fails open')
    hashes={name:digest(Path(name)) for name in ('DECOMPOSITION_PROTOCOL.md','DECOMPOSITION_LOCK.json',
                                                'generated-decomposition-fixture.json')}
    result={'synthetic_all_arms_tiny_bf16_cpu':tiny,'private_checkpoint_weights_loaded':False,
            'source_or_semantic_role_rows_read':False,'historical_scores_read':False,'cuda_or_network_called':False,
            'tamper_prevents_role_map_read':guarded,'both_anchor_roles_recovered':oriented,
            'paired_word_token_and_residual_practical_gates_exact':stats,'complete_suite_budget_scalar_exact':True,
            'artifact_hashes':hashes}
    print('E200 stage fixture',write(output,result,sync=True))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    main(p.parse_args().output)
