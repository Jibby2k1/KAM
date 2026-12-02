"""Generated only. No file- or model-loading inputs are accepted."""

from dataclasses import replace
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import struct

import torch
import transformers
from transformers.models.llama import modeling_llama

from bf16_shadow import MAX_POSITIVE_WORD, SCALE_POWER, additive_shadow, brackets, tensor_from_words, units, words
from continuation import Geometry, forward, four_cells, same
from pinned_e500_patch import bits


HERE = Path(__file__).resolve().parent
PROSPECT = '6af241d0826f5717a24cc6d902ebd0326eea299133aab0b40af9d3acdc01865c'
E500_PATCH = 'ed9ce298f6e0e28b6ad9e4efe86e68e897e16bd7c3795dfbd399d0747e76606f'
LOCAL_HF = '46d313ec0f1116bcc1bb7f2379467ab249c140415c64fb758e2d5915cd8b89a5'
LAYER = 1
GEN_SHAPES = ((3,24,517019),(4,32,517037))


def rejection(fn, expected):
    try:
        fn()
    except ValueError as error:
        if str(error)==expected:
            return
        raise
    raise AssertionError(expected)


def check_provenance():
    pins=((HERE/'PROSPECTIVE_E517.md',PROSPECT),(HERE/'pinned_e500_patch.py',E500_PATCH),
          (Path(modeling_llama.__file__),LOCAL_HF))
    assert transformers.__version__=='5.14.0'
    assert all(sha256(path.read_bytes()).hexdigest()==digest for path,digest in pins)


def hf_model():
    c=transformers.LlamaConfig(vocab_size=512,hidden_size=48,intermediate_size=72,num_hidden_layers=3,
        num_attention_heads=6,num_key_value_heads=2,pad_token_id=0,max_position_embeddings=256,
        attention_dropout=0.0,use_cache=False)
    c._attn_implementation='sdpa'
    torch.manual_seed(517061)
    return transformers.LlamaForCausalLM(c).eval().requires_grad_(False).to(dtype=torch.bfloat16)


def geometry(batch,width,seed):
    g=torch.Generator(device='cpu').manual_seed(seed)
    raw=torch.randint(4,511,(batch,width),generator=g)
    row=torch.arange(batch)
    cols=torch.arange(width)
    pads=(2*row+seed%3)%5
    with_left=cols[None,:]>=pads[:,None]
    selected=torch.zeros((batch,width),dtype=torch.bool)
    offsets=torch.tensor([0,1,3,5,7,9])
    selected[row[:,None],pads[:,None]+offsets[None,:]]=True
    guards=with_left & (cols[None,:]>=width-7)
    live=guards|selected
    positions=(with_left.long().cumsum(-1)-1).clamp_min(0)+(4+row*7)[:,None]
    src=torch.where(with_left,raw,0)
    dst=src.clone()
    dst[selected]=(src[selected]+211)%500+5
    mask=((cols[:,None]>=cols[None,:])[None,None,:,:] & live[:,None,None,:]).contiguous()
    targets=torch.randint(12,500,(batch,),generator=g)
    geo=Geometry(src,dst,with_left,live,selected,guards,mask,positions,width-1-(row%2),targets)
    geo.validate()
    invalid=geo.attention.clone()
    invalid[0,0,-1,-1]=~invalid[0,0,-1,-1]
    rejection(replace(geo,attention=invalid).validate,'e517-exact-fixed-causal-attention-support')
    return geo


def reference_real(bf16_bits):
    # IEEE binary32 has the same exponent and sign fields as BF16.
    f32=struct.unpack('>f',struct.pack('>I',bf16_bits<<16))[0]
    return F.from_float(f32)


def numeric_fixture():
    Q=2**SCALE_POWER
    valid=[v for v in range(65536) if v&0x7fff<=MAX_POSITIVE_WORD]
    for v in valid:
        expected=reference_real(v)
        actual=units(v)
        assert F(actual,Q)==expected
        inverse=0 if actual==0 else v
        assert brackets(actual)==(inverse,inverse,inverse)
    rng=Random(517079)
    count=0
    rejected=0
    for _ in range(4096):
        inputs=[valid[rng.randrange(len(valid))] for _ in range(3)]
        low,plus,add=map(reference_real,inputs)
        desired=plus+add-low
        scaled=desired*Q
        assert scaled.denominator==1
        n=scaled.numerator
        if abs(desired)>reference_real(MAX_POSITIVE_WORD):
            rejection(lambda:brackets(n),'e517-exact-shadow-outside-finite-BF16-bracket')
            rejected+=1
            continue
        rounded=brackets(n)
        dlo,dne,dhi=map(reference_real,rounded)
        assert dlo<=desired<=dhi
        assert min(desired-dlo,dhi-desired)==abs(dne-desired)
        if dlo!=dhi:
            assert abs((rounded[0]&0x7fff)-(rounded[2]&0x7fff))==1
            if 2*desired==dlo+dhi:
                assert rounded[1]%2==0
        count+=1
    # At the midpoint above 1, the smallest positive BF16 increment picks the upper neighbor.
    # Computing the sum in binary64 rounds it to the midpoint and returns the lower (even) neighbor.
    desired=F(1)+F(1,256)+F(1,Q)
    code=brackets(int(desired*Q))[1]
    assert code==0x3f81
    unsafe=torch.tensor(float(desired),dtype=torch.float64).to(torch.bfloat16)
    assert words(unsafe)[0]==0x3f80
    # Large then tiny then subtract the same large projection still yields the tiny state.
    z=units(0x7f7f)+units(1)-units(0x7f7f)
    assert z==1 and brackets(z)==(1,1,1)
    negative_half=-(Q+Q//256)
    assert brackets(negative_half)==(0xbf81,0xbf80,0xbf80)
    adjacent=Q+3*(Q//256)
    assert brackets(adjacent)==(0x3f81,0x3f82,0x3f82)
    assert units(0x0080)-units(0x007f)==1
    rejection(lambda:units(0x7f80),'e517-nonfinite-or-invalid-bf16')
    rejection(lambda:brackets(units(0x7f7f)+1),'e517-exact-shadow-outside-finite-BF16-bracket')
    ref=torch.zeros((1,1,5),dtype=torch.bfloat16)
    parts=[tensor_from_words(indices,ref) for indices in
           ([0x8001,0x7f7f,0,0,0x8000],[0x3f80,0x7f7f,0xbf80,0x3f80,0],
            [0x3b80,1,0xbb80,0,0],[0x3f80,1,0xbf80,0x3f80,0])]
    mixed=additive_shadow(*parts)
    assert words(mixed.nearest)==[0x3f81,1,0xbf80,0x3f80,0]
    assert mixed.summary['inexact_halfway_ties']==1
    return {'finite_words_exhaustive':len(valid),'random_finite_brackets':count,
            'random_outside_finite_range_rejected':rejected,'floating_64_double_round_counterexample':True}


def scores(table,geo):
    i=torch.arange(len(geo.target))
    h=table[i,geo.query_positions].double()
    gold=h[i,geo.target]
    other=h.scatter(1,geo.target[:,None],float('-inf')).max(1).values
    return {'word_NLL_single_token':(torch.logsumexp(h,dim=1)-gold).tolist(),
            'signed_gold_margin':(gold-other).tolist()}


def measures(scored):
    result={}
    for label in scored['00']:
        lift=lambda k:[F.from_float(v) for v in scored[k][label]]
        rows=[]
        transport_sign_change=0
        rectangle_sign_change=0
        sign=lambda x:(x>0)-(x<0)
        for s00,s10,s01,s11,sdown,snearest,sup in zip(*(lift(k) for k in ('00','10','01','11','down','nearest','up')),
                                                        strict=True):
            full=s11-s10-s01+s00
            rect=snearest-s10-s01+s00
            transport=s11-snearest
            assert rect+transport==full
            transport_sign_change+=int(len({sign(s11-anchor) for anchor in (sdown,snearest,sup)})>1)
            rectangle_sign_change+=int(len({sign(anchor-s10-s01+s00) for anchor in (sdown,snearest,sup)})>1)
            rows.append((s00,s10,s01,s11,full,rect,transport,abs(sdown-snearest),abs(sup-snearest)))
        names=('base','key','value','joint','end_interaction','finite_rectangle','finite_transport',
               'floor_absolute_sensitivity','ceil_absolute_sensitivity')
        result[label]={name:float(sum(x)/len(x)) for name,x in zip(names,zip(*rows,strict=True),strict=True)}
        i=(sum(r[4] for r in rows)/len(rows))
        result[label]['mean_interaction_exact_from_dyadics']=f'{i.numerator}/{i.denominator}'
        result[label]['transport_sign_diff_across_three_casts_count']=transport_sign_change
        result[label]['rectangle_sign_diff_across_three_casts_count']=rectangle_sign_change
    return result


def model_fixture():
    model=hf_model()
    before=parameter_fingerprint(model)
    rows=[]
    for b,w,seed in GEN_SHAPES:
        geo=geometry(b,w,seed)
        for side,(host,other) in enumerate(((geo.host,geo.alternate),(geo.alternate,geo.host))):
            states,old=four_cells(model,geo,host,other,LAYER)
            originals={name:state.clone() for name,state in states.items()}
            shadows=additive_shadow(*(states[k] for k in ('00','10','01','11')))
            runs={k:forward(model,geo,host,LAYER,cut=True,replacement=x)[0] for k,x in
                  (('down',shadows.down),('nearest',shadows.nearest),('up',shadows.up))}
            again,_,_=forward(model,geo,host,LAYER,cut=True,replacement=shadows.nearest)
            same(again,runs['nearest'],'e517-bitwise-repeated-nearest-shadow')
            assert all(bits(originals[k],state) for k,state in states.items())
            assert shadows.summary['displacements']['local_mixed']['nonzero_coordinates']>0
            rows.append({'batch':b,'width':w,'generated_seed':seed,'direction':side,
                         'fixed_layer':LAYER,'same_cut_capture_and_same_residual_replays':4,
                         'norm_only_failed_exact_parity':True,'nearest_shadow_repeat_exact':True,
                         'scope_geometry_preserved':True,'quantization':shadows.summary,
                         'outcomes':measures({name:scores(logits,geo) for name,logits in {**old,**runs}.items()})})
    assert parameter_fingerprint(model)==before
    return {'same_generated_parameters_before_after':True,'shape_and_direction':rows}


def parameter_fingerprint(model):
    digest=sha256()
    for name,tensor in model.named_parameters():
        digest.update(name.encode('ascii'))
        digest.update(tensor.detach().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.digest()


if __name__=='__main__':
    torch.set_num_threads(1)
    check_provenance()
    doc={'study':'kam-e517-llama-additive-shadow-v1','generated_only':True,'native_artifact_roles_opened':0,
         'transformers':transformers.__version__,'torch':torch.__version__,'thread_count':torch.get_num_threads(),
         'rounding':numeric_fixture(),'generated_model':model_fixture()}
    print(json.dumps(doc,sort_keys=True,separators=(',',':'),allow_nan=False))
