"""Independent generated rational checks of the same-prefix and two-token claims."""

from fractions import Fraction as Q
import json
from random import Random


def estimate(x, p, depth):
    normalized=x/(1+abs(x))
    return normalized+Q(p,depth+3), Q(2)*normalized-Q(p,depth+5)


def step(tape, positions, allowed, depth):
    reads=[]
    for query, current in enumerate(tape):
        qpos=positions[query]
        selected=[(positions[k],estimate(tape[k],positions[k],depth))
                  for k in range(query+1) if allowed[query][k]]
        mass=[1+abs(key)+abs(qpos-pos) for pos,(key,value) in selected]
        update=sum(w*value for w,(_,(_,value)) in zip(mass,selected,strict=True))/sum(mass) if mass else Q(0)
        # Bounded finite arithmetic keeps generated rational tapes small at all depths.
        zone=((64*(current+update))//1)%513
        reads.append(Q(zone,64))
    return reads


def randomized_prefixes():
    rng=Random(543071)
    depth_count=0
    masked=0
    row_local=0
    for _ in range(4096):
        width=rng.randrange(2,10)
        cue=rng.randrange(width-1)
        absolute=sorted(rng.sample(range(30),width))
        x=[rng.randrange(-10,11) for _ in absolute]
        y=x.copy()
        for p in range(cue+1,width):
            y[p]+=rng.choice((-4,-3,1,2))
        embedded=lambda tape:[Q(v+2*p,8) for v,p in zip(tape,absolute,strict=True)]
        a,b=embedded(x),embedded(y)
        if cue>0:
            changed=x.copy()
            changed[rng.randrange(cue)]+=1
            delta=embedded(changed)
            assert a!=delta and estimate(a[cue],absolute[cue],0)==estimate(delta[cue],absolute[cue],0)
            row_local+=1
        depths=rng.randrange(1,6)
        for i in range(depths):
            permissions=[[bool(rng.getrandbits(1)) for _ in absolute] for _ in absolute]
            if not permissions[cue][cue]:
                masked+=1
            assert a[:cue+1]==b[:cue+1]
            assert estimate(a[cue],absolute[cue],i)==estimate(b[cue],absolute[cue],i)
            a=step(a,absolute,permissions,i)
            b=step(b,absolute,permissions,i)
            assert a[:cue+1]==b[:cue+1]
            assert estimate(a[cue],absolute[cue],i+1)==estimate(b[cue],absolute[cue],i+1)
            depth_count+=1
    return {'generated_suffix_edit_tapes':4096,'depth_stages_checked':depth_count,
            'stages_without_self_key_at_cue':masked,'earlier_edits_layer_zero_exact':row_local}


def exact_attention_witness():
    def run(tokens, rows):
        h=[(Q(1),Q(v)) for v in tokens]
        q=(h[1][0],Q(0))
        kv=[(h[i],h[i][1]) for i in rows]
        logits=[sum(a*b for a,b in zip(q,k,strict=True)) for k,_ in kv]
        assert all(x==1 for x in logits)
        weights=[Q(1,len(rows))]*len(rows)
        # Exponentials cancel exactly for the shared nonzero logits.
        residual=(h[1][0],h[1][1]+sum(p*v for p,(_,v) in zip(weights,kv,strict=True)))
        return ((h[1],h[1][1]),(residual,residual[1]))
    a=run((0,0),(0,1))
    b=run((2,0),(0,1))
    assert a==(((1,0),0),((1,0),0))
    assert b==(((1,0),0),((1,1),1))
    assert run((2,0),(1,))==run((0,0),(1,))==a
    assert run((0,0),(0,1))==run((0,0,7),(0,1))==a
    return {'query_nonzero':True,'exact_identical_first_logits':[1,1],
            'causal_softmax_weights':['1/2','1/2'],'cue_token_both_worlds':0,
            'earlier_only_edit':[0,2],'layer_zero_cue_projected_pair':[[1,0],0],
            'layer_one_cue_projected_pairs':[[[1,0],0],[[1,1],1]],
            'masking_earlier_donor_drops_effect':True,'later_only_edit_no_difference':True}


if __name__=='__main__':
    print(json.dumps({'study':'kam-e543-causal-donor-prefix-v1','generated_only':True,
                      'prefix':randomized_prefixes(),'exact_two_token':exact_attention_witness()},
                     sort_keys=True,separators=(',',':')))
