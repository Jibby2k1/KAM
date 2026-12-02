"""Generated tokenizer, geometry, mask isolation and explicit position-ID fixtures."""
from argparse import ArgumentParser
import json
from pathlib import Path
from hashlib import sha256

from diagnose import ANCHOR
from visibility import board,materialize,normalized_words_grounded,overlapping_tokens,suffix_gap


HERE=Path(__file__).resolve().parent


def cpu_mask():
    import torch
    from torch.nn import functional as F

    torch.set_num_threads(1)
    g=torch.Generator().manual_seed(245113)
    vocab=257; hidden=24; width=80
    tokens=torch.randint(0,vocab,(width,),generator=g)
    emb=torch.randn(vocab,hidden,generator=g,dtype=torch.float64)
    proj=[tuple(torch.randn(hidden,hidden,generator=g,dtype=torch.float64)/5 for _ in range(4)) for _ in range(3)]
    out=torch.randn(hidden,vocab,generator=g,dtype=torch.float64)
    a,b=(26,32),(34,40)
    masks=board(width,3,60,(32,34),a,b,{32,33,52},6)
    delta=128
    base,gapped=suffix_gap(width,63,delta)
    assert tuple(v+delta for v in base[63:])==gapped[63:] and base[:63]==gapped[:63]
    axis=torch.linspace(.001,.01,hidden,dtype=torch.float64)
    outer=torch.arange(width,dtype=torch.float64).unsqueeze(1)*axis

    def run(t,masked,omit_intermediate=False):
        h=emb[t]+outer
        causal=torch.ones(width,width,dtype=torch.bool).tril()
        key=causal.clone()
        key[:,list(masked)]=False
        assert key.any(dim=-1).all()
        for i,(Wq,Wk,Wv,Wo) in enumerate(proj):
            q,k,v=h@Wq,h@Wk,h@Wv
            mask=causal if omit_intermediate and i==1 else key
            z=F.scaled_dot_product_attention(q,k,v,attn_mask=mask)
            h=h+torch.tanh(z@Wo)
        return h@out

    read=slice(63,69)
    full=run(tokens,masks['full'])
    assert torch.equal(full,run(tokens,masks['full_noop']))
    serial={}
    for mode in ('cue_masked','sham_masked'):
        m=masks[mode]
        changed=tokens.clone()
        changed[list(m)]=(changed[list(m)]+1)%vocab
        raw=run(tokens,m)
        assert torch.equal(raw[read],run(changed,m)[read])
        assert not torch.equal(full[read],run(changed,masks['full'])[read])
        assert not torch.equal(run(tokens,m,True)[read],run(changed,m,True)[read])
        visible=tokens.clone()
        visible[35]=(visible[35]+1)%vocab  # visible canonical mention in both arms
        assert not torch.equal(raw[read],run(visible,m)[read])
        future=tokens.clone(); future[70:]=(future[70:]+1)%vocab
        assert torch.equal(raw[:70],run(future,m)[:70])
        serial[mode]=True
    return {'generated_prefix_future_mask_mutation_isolation_exact':serial,'unmasked_key_mutation_changed_tail':True,
            'one_layer_leak_negative_control_detected':True,'same_view_noop_bitwise_equal':True,'position_gap_geometry_exact':True,
            'generated_attention_backend':'torch CPU float64 SDPA multi-layer','checkpoint_backend_certified':False}


def tokenize(path,spec):
    from tokenizers import Tokenizer
    t=Tokenizer.from_file(str(path))
    assert sha256(path.read_bytes()).hexdigest()==spec['tokenizer_sha256']
    d=('The old lane passed a small house. During a quiet autumn evening by the river, '
       'Lucía moved the silver vial before closing the chamber. '
       'There was another report in a dusty local archive. '
       'The baker returned to a narrow kitchen. Rosa heard a bell and Tomas waited alone.')
    candidates=['Lucía','Rosa','Tomas']
    offsets=[{'start':d.index(k),'end':d.index(k)+len(k)-1} for k in candidates]
    q={'idx':9,'query':'@placeholder moved the silver vial.', 'answers':[{**offsets[0],'text':'Lucía'}]}
    row={'idx':8,'source':'invented','passage':{'text':d,'entities':offsets},'qas':[q]}
    status,case=materialize(row,q,t,spec)
    assert status=='admitted',status
    assert case['answer']=='Lucía' and set(case['candidate_inventory'])==set(candidates)
    assert case['support_overlap']>=1 and case['support_overlap']>case['sham_overlap']
    left,right=[set(case['mask_positions'][z]) for z in ('cue_masked','sham_masked')]
    assert not left & right and not (left|right)&set(case['mention_positions']) and len(left)==len(right)==spec['mask_width']
    prefix=case['article_token_offset']; pos=sorted(left|right)
    enc=t.encode(d,add_special_tokens=False)
    ref=overlapping_tokens(enc.offsets,{(v['start'],v['end']+1) for v in offsets})
    assert all(i-prefix not in ref for i in pos)
    words=normalized_words_grounded('Zoe\u0308 followed the Œuvre route.')
    assert words[0]==('zoë',0,4) and words[3][0]=='œuvre'
    return {'generated_native_like_case_used_exact_llama_tokenizer':True,'literal_answer_and_other_candidate_keys_survive_both_masks':True,
            'unicode_alias_normalization_offsets':True,'fixed_source_positions_and_output_shape':True}


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--tokenizer',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    a=p.parse_args()
    spec=json.loads((HERE/'E245_LOCK.json').read_bytes())
    evidence={'passed':True,'generated_only':True,**tokenize(a.tokenizer,spec),**cpu_mask()}
    with a.out.open('x') as f:
        json.dump(evidence,f,indent=2,sort_keys=True,allow_nan=False); f.write('\n')
