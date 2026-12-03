"""Generated complete schedules, exact BF16 stencil and physical hook fixture."""

import argparse
from fractions import Fraction as Q
from hashlib import sha256
from itertools import product
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

import ray_bf16_e655 as oracle
import represented_e632 as geom
import represented_e663 as state
import run_e663 as run
from engineering_e663 import basis_weights, make_receipt


def bf16(x):
    z=np.ascontiguousarray(x,dtype='<f4').view('<u4')
    return ((z+0x7fff+((z>>16)&1))>>16).astype('<u2')


def generated_rectangle(seed):
    rng=np.random.Generator(np.random.PCG64(seed))
    values=np.zeros((2,*geom.FULL_SHAPE),dtype='<u2')
    for l,p in product(range(2),repeat=2):
        host=np.float32(.27)*rng.standard_normal((4,7,4096),dtype=np.float32)
        raw=np.float32(.039 if l==p else .012)*rng.standard_normal(host.shape,dtype=np.float32)
        for v in range(4):
            values[l,2*v,geom.BANDS[geom.POSITIONS[p]],:]=bf16(host[v])
            values[l,2*v+1,geom.BANDS[geom.POSITIONS[p]],:]=bf16(host[v]+raw[v])
    for l,v in product(range(2),range(8)):
        values[l,v,13,v%2]=0x3f80 if v%2 else 0
        values[l,v,42,(v//2)%2]=0x3f80 if (v//2)%2 else 0
    if seed==663139:
        values[0,0,45,0]=0x8001
        values[0,1,45,0]=0x3f81
        values[1,0,52,0]=0x8000
        values[1,1,52,0]=0
    return values


def fixtures_exact(library):
    w=state.Worker(library,run.Budget(monotonic()))
    raw=generated_rectangle(663139)
    rollup=state.Audit()
    family=sha256(b'generated-only-e663-physical').hexdigest()
    prepared=w.prepare('commissioning',family,'010',raw,rollup)
    assert rollup.raw_wide==rollup.weighted_wide==2
    checks=0
    for recipient,menu in enumerate(prepared.menus):
        weights=basis_weights(menu.members,menu.depth)
        rendered=tuple(menu.words(i) for i in range(len(weights)))
        rows=geom.BANDS[geom.POSITIONS[recipient]]
        for view,relative,channel in product(range(8),range(7),(0,1,127,1024)):
            h,d=tuple(map(int,(raw[recipient,view,rows[relative],channel],
                               raw[recipient,view^1,rows[relative],channel])))
            index=(view,relative,channel)
            output=tuple(int(z[index]) for z in rendered)
            target=Q(oracle.unit_value(h)+oracle.unit_value(d),2)
            assert sum(w*oracle.unit_value(z) for w,z in zip(weights,output,strict=True))==target*(1<<menu.depth)
            if h==d:
                assert set(output)=={h}
            for i,t in enumerate((1,2,3)):
                assert int(prepared.ray_words[recipient,recipient,i,*index])==oracle.interpolate(h,d,t)
            checks+=1
        assert menu.best_probe==max(range(len(menu.changed)),key=lambda i:(menu.changed[i],-i))
        assert len(set(menu.hashes))==len(menu.hashes)
    # Independently corrupt one packed state, and check the locked replay aborts.
    original=prepared.menus[0]
    poison=bytes([original.masks[0][0]^1])+original.masks[0][1:]
    from dataclasses import replace
    bad=replace(original,masks=(poison,*original.masks[1:]))
    # First coordinate is nonconstant in the exponent-gap fixture.
    try:
        bad.words(0)
    except ValueError as exc:
        assert str(exc)=='e663-issued-weighted-state-prelocked-bits'
    else:
        raise AssertionError('altered stencil word passed exact commitment')
    return prepared,{'independent_per_coordinate_fraction_centroids':checks,
                     'independent_raw_quarter_word_checks':3*checks,'actual_compiled_weighted_and_raw_wide_bands':2,
                     'whole_generated_family_mask_and_word_guards':True,
                     'first_actual_binary_family_support':rollup.planned}


class FakeOps:
    valid=staticmethod(lambda value,shape:value.shape==shape and geom.finite_bf16(value))
    clone=staticmethod(np.copy)
    equal=staticmethod(np.array_equal)
    from_bits=staticmethod(np.copy)
    to_bits=staticmethod(np.copy)
    select=staticmethod(lambda tensor,rows:np.take(tensor,rows,axis=1))

    @staticmethod
    def insert(tensor,rows,values):
        tensor[:,list(rows)]=values


class Layer:
    def __init__(self):
        self._forward_pre_hooks={}
        self._forward_hooks={}

    def register_forward_pre_hook(self,fn,*,with_kwargs):
        assert with_kwargs and not self._forward_pre_hooks
        self._forward_pre_hooks[0]=fn
        return SimpleNamespace(remove=lambda:self._forward_pre_hooks.pop(0))


class Array(np.ndarray):
    def contiguous(self):
        return np.ascontiguousarray(self)


class Backbone:
    def __init__(self,host,mask,positions):
        self.layers=[Layer() for _ in range(geom.LAYERS)]
        self.host,self.mask,self.positions=host,mask,positions
        self.issued=None

    def __call__(self,*,input_ids,attention_mask,position_ids,use_cache):
        assert input_ids.shape==(8,68) and attention_mask is self.mask and position_ids is self.positions and not use_cache
        layer=self.layers[16]
        result=layer._forward_pre_hooks[0](layer,(self.host,),{})
        self.issued=result[0][0]
        return SimpleNamespace(last_hidden_state=self.issued.view(Array))


def real_hook(plan):
    wrapper=object.__new__(run.Physical)
    wrapper.t=SimpleNamespace(long='long',as_tensor=lambda x,**_:x)
    wrapper.calls=run.Calls('commissioning')
    wrapper.bound=lambda: None
    wrapper.families,wrapper.role=(plan.family,),plan.role
    wrapper.tokens=np.zeros((1,2,8,68),dtype='<i8')
    wrapper.ops=FakeOps()
    wrapper.physical,wrapper.positions=geom.causal_mask(),np.arange(68)
    net=Backbone(plan.hosts[1],wrapper.physical,wrapper.positions)
    wrapper.model=SimpleNamespace(model=net,modules=lambda:net.layers,
                                  lm_head=lambda x:np.zeros((len(x),geom.VOCAB),dtype='<u2'))
    output,_=wrapper(0,1,'technical',prepared=plan,position='late',action=('weighted',1))
    assert output.shape==(8,geom.VOCAB) and wrapper.calls.total()==1
    assert np.array_equal(net.issued[:,52:59],plan.menus[1].words(1))
    assert np.array_equal(net.issued[:,:52],net.host[:,:52]) and np.array_equal(net.issued[:,59:],net.host[:,59:])
    assert not any(layer._forward_pre_hooks for layer in net.layers)
    net.host=np.array(net.host,copy=True)
    net.host[0,67,0]^=1
    try:
        wrapper(0,1,'technical',prepared=plan,position='late',action=('weighted',1))
    except ValueError as exc:
        assert str(exc)=='e632-all-68-host-rows-exact-before-write'
    else:
        raise AssertionError('altered pre-hook host word passed')
    assert not any(layer._forward_pre_hooks for layer in net.layers)


class MockDriver:
    def __init__(self,counts):
        self.calls=counts
        self.bits=np.zeros((2,*geom.FULL_SHAPE),dtype='<u2')

    def __call__(self,f,r,category,observe=False,readout=True,**extra):
        self.calls.take(category)
        action=extra.get('action')
        value=0x3f80+f+r
        if action and action!='same-world':
            kind,i=action
            value+=(i+1)*(2 if kind=='weighted' else 1)+int(extra['position']=='late')*17
        return (np.full((8,2),value,dtype='<u2') if readout else None,self.bits[r] if observe else None)

    @staticmethod
    def words(output):
        return output

    @staticmethod
    def compact_words(output,*_):
        return output


def schedule(role,temp):
    counts=run.Calls(role)
    driver=MockDriver(counts)
    tally=dict.fromkeys(run.CANARIES,0)
    anchors,_,raw_time=run.initial(driver,lambda:None,tally)
    handles,strata=state.source_roster(role)
    tiny=SimpleNamespace(depth=1,members=(bytes([1])+bytes(31),bytes([2])+bytes(31)),best_probe=1)
    pseudo=SimpleNamespace(menus=(tiny,tiny))
    planned={'merged_states':4*len(handles)}
    with patch.object(state.Audit,'seal',return_value=planned):
        planner=SimpleNamespace(prepare=lambda *_:pseudo)
        plans,dose,actual,worst,noop=run.capture(driver,planner,handles,strata,role,anchors,lambda:None,tally)
    counts.freeze(dose['merged_states'])
    run.edited_probes(driver,plans,anchors,lambda:None,tally)
    counts.verify(before_score=True)
    assert counts.total()==2*len(handles)+160
    assert list(tally.values())==[128]*len(tally)
    common={'role':role,'families':len(handles),'study':run.STUDY}
    timing=dict(zip(run.TIMING_FIELDS,(8.,10.,.1,5.,.15,.16),strict=True))
    header=run.support_headers(plans)
    independent=sha256(b'kam-e663-support-metadata-v1\n'+b''.join(x.tobytes() for x in header)).hexdigest()
    assert run.support_metadata_sha256(header)==independent
    tech=run.technical_card(common,tally,dose,counts,timing,96*2**30,4096,
                            {'compiler':'generated','library_sha256':'a'*64},independent)
    planned_t=5472 if role=='commissioning' else dose['merged_states']
    assert tech['assessment_projected_seconds']==1.25*(8.+12.8+5.+2304*.15+planned_t*.16)
    packet=run.score(driver,role,plans,planned_t,independent)
    counts.verify()
    assert packet['raw_words'][0,-1,1,0,0,0,0]==0x3f80+len(handles)
    if role=='assessment':
        assert packet['weighted_words'][0,0,0,0,0]==0x3f82
        assert packet['weighted_words'][3,0,0,0,0]==0x3f80+1+4+17
    path=temp/role
    path.mkdir()
    technical_pin=run.inherited.write(path/'technical.safe.json',run.inherited.wire(tech))
    result=run.publish(SimpleNamespace(output=path,role=role),common,technical_pin,packet,counts,12.,4096)
    card=json.loads((path/'score.safe.json').read_bytes())
    assert result==sha256((path/'score.safe.json').read_bytes()).hexdigest()
    assert card['technical_sha256']==technical_pin
    raw=(path/'compact.private.npz').read_bytes()
    assert sha256(raw).hexdigest()==card['compact']['sha256']
    with ZipFile(io.BytesIO(raw)) as files:
        assert files.namelist()==[name+'.npy' for name in packet]
    with np.load(io.BytesIO(raw),allow_pickle=False) as data:
        assert all(np.array_equal(a,data[k]) for k,a in packet.items())
    return counts.total()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--library',type=Path,required=True)
    a=p.parse_args()
    prepared,receipt=fixtures_exact(a.library)
    real_hook(prepared)
    with TemporaryDirectory(prefix='e663-generated-schedules-') as folder:
        simulated={role:schedule(role,Path(folder)) for role in geom.ROLES}
    assert simulated=={'commissioning':416,'assessment':3232}
    assert make_receipt()['model_calls']==0
    print(json.dumps(receipt|{'mock_complete_call_schedules_with_512_weighted':simulated,
                             'real_weighted_hook_off_band_and_mismatch_checked':True,
                             'source_roles_opened':0,'actual_model_calls':0},
                     sort_keys=True,separators=(',',':')))


if __name__=='__main__':
    main()
