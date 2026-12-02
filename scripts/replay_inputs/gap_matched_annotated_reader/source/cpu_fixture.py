"""Generated tokenizer, candidate-order and causal mask checks without loading a reader."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.nn.functional import scaled_dot_product_attention

from common import HERE, digest, plan, require, write
from geometry import mask
from grade import fixture as grade_fixture
from prepare_source import geometry_fixture, open_tokenizer, verify_dev_gate
from reader import prepare_batch, scalar_geometry, synthetic


def cpu_attention(torch,batch,keys,ids):
    latent=ids.float().unsqueeze(-1)
    basis=torch.arange(1,9,dtype=torch.float32)
    values=torch.sin(latent*basis/997.)
    group=values.unsqueeze(1)
    return scaled_dot_product_attention(group,group,group,attn_mask=mask(torch,keys))


def checks(args):
    cfg=plan(); torch.set_num_threads(1)
    token=geometry_fixture(open_tokenizer(args.tokenizer,cfg),cfg)
    keys=token['label_tokens']; width=64
    rows=synthetic(4,width,cfg['canary']['seed']);batch=prepare_batch(torch,rows,width,0,'cpu',keys)
    parity=scalar_geometry(torch,batch,rows,width)
    hidden=batch.valid & ~batch.local_keys
    changed=batch.ids.clone();changed[hidden]+=600
    ordinary=cpu_attention(torch,batch,batch.valid,batch.ids)
    altered=cpu_attention(torch,batch,batch.valid,changed)
    keep=cpu_attention(torch,batch,batch.local_keys,batch.ids)
    keep_changed=cpu_attention(torch,batch,batch.local_keys,changed)
    future=batch.ids.clone();future[:,-1]+=400
    require(torch.equal(keep[:,:,-1],keep_changed[:,:,-1]) and not torch.equal(ordinary[:,:,-1],altered[:,:,-1])
            and torch.equal(ordinary[:,:,:-1],cpu_attention(torch,batch,batch.valid,future)[:,:,:-1]),
            'generated masked-token causal parity differs')
    with TemporaryDirectory() as temp:
        file=Path(temp)/'dev.json'
        x={'study':cfg['study'],'role':'dev','rows':96,'score_complete':True,'plan_sha256':digest(HERE/'plan.json'),
           'protocol_sha256':digest(HERE/'PROTOCOL.md'),'competence':{'passed':False,'point_full_pooled_exact':.59,'point_margin_over_nearest':-.1}}
        d=write(file,x)
        try:
            verify_dev_gate(file,d,cfg)
        except ValueError:
            pass
        else:
            raise ValueError('generated failed dev improperly authorizes held')
    out={'offset_and_label_fixture':token,'independent_grade_orientation_and_ties':grade_fixture(),
         'scalar_causal_geometry':parity,'generated_sdpa_mask_and_future_exact':True,'failed_dev_cannot_authorize_held':True,
         'native_held_opened':False,'actual_llama_or_adapter_inference':False}
    print('E191 generated CPU receipt',write(args.output,out,sync=True))


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__);parser.add_argument('--tokenizer',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);checks(parser.parse_args())
