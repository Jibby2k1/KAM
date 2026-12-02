"""Independent generated mechanism, geometric injury, and interpolation checks."""

from fractions import Fraction as Q
from hashlib import sha256
import json
from math import exp, log, log1p
from pathlib import Path
from random import Random
import struct

from donor_geometry import (Donor, GRID, Projection, UNIT, common_ratio, describe, exact_bf16_round,
                            interpolate, ordering, qualify, select_unrelated, units)


PROSPECT = '58715365cf56133106ebdc20e9defae6cff4aa313c56352c364371d00cd59e0a'
DIM = 12
SHAPE = 'generated-pointer/single-layer/six-slots'


def vec(*terms):
    values=[0]*DIM
    for index,value in terms:
        values[index]=UNIT*value
    return tuple(values)


def records(address, value, nuisance, *, active=0, scale=1):
    keys=[vec((7,1))]*6
    vals=[vec((7,1),(10,-1))]*6
    keys[active]=vec((address,scale),(nuisance,1))
    vals[active]=vec((address,value*scale),(nuisance,1))
    return Projection(tuple(keys),tuple(vals))


def negative(label, thunk):
    try:
        thunk()
    except ValueError as error:
        assert str(error)==label
        return
    raise AssertionError(label)


def analytical_examples():
    # An exact causal signed-radial failure with 3 positive and 3 negative value slots.
    high=64
    host_values=(high,)*3+(-high,)*3
    authentic=(0,)*6
    actual_delta=tuple(z-r for r,z in zip(host_values,authentic,strict=True))
    cyclic_delta=actual_delta[3:]+actual_delta[:3]
    sham=tuple(r+d for r,d in zip(host_values,cyclic_delta,strict=True))
    assert sum(d*d for d in actual_delta)==sum(d*d for d in cyclic_delta)
    assert sum(x*x for x in sham)==4*sum(x*x for x in host_values) and not any(authentic)
    assert sum(r*d for r,d in zip(host_values,actual_delta,strict=True))==-6*high*high
    assert sum(r*d for r,d in zip(host_values,cyclic_delta,strict=True))==6*high*high
    p=(Q(1,4),)*3+(Q(1,12),)*3  # These are realized by a factor-three softmax weight ratio.
    margin=lambda values:Q(3*high,4)-sum(w*v for w,v in zip(p,values,strict=True))
    no_edit,actual,control=[margin(one) for one in (host_values,authentic,sham)]
    assert (no_edit,actual,control)==(16,48,-16)
    assert log1p(exp(-float(control)))-log1p(exp(-float(no_edit)))>15.999

    # Matching both radial profiles leaves the attached K/V cross-angle unrestricted.
    neutral=vec((0,1))
    fixed=Projection((neutral,)*6,(neutral,)*6)
    plus=vec((0,1),(1,1))
    minus=vec((0,1),(1,-1))
    true=Projection((plus,)*6,(plus,)*6)
    other=Projection((plus,)*6,(minus,)*6)
    truth=describe(fixed,true)
    rival=describe(fixed,other)
    assert truth==rival and qualify(truth,rival)
    dot=lambda e:sum((x-r)*(y-r) for x,y,r in zip(e.key[0],e.value[0],neutral,strict=True))//UNIT**2
    assert (dot(true),dot(other))==(1,-1)
    return {'equal_dose_sham_minus_unedited_NLL':16.0,'equal_dose_post_norm_sq_sham_over_host':4,
            'same_dose_and_radial_opposite_KV_step_dot':[dot(true),dot(other)]}


def round_reference(bits):
    return Q.from_float(struct.unpack('>f',struct.pack('>I',bits<<16))[0])*UNIT


def interpolation_checks():
    neutral=vec((0,1))
    host=Projection((neutral,)*6,(neutral,)*6)
    a1=vec((0,1),(1,1))
    b2=vec((0,1),(2,2))
    a2=vec((0,1),(1,2))
    pure=Projection((a1,)*6,(a1,)*6)
    larger=Projection((b2,)*6,(b2,)*6)
    inconsistent=Projection((b2,)*6,(a2,)*6)
    true_geo=describe(host,pure)
    assert true_geo.joint==1 and describe(host,larger).joint==4
    p=common_ratio(true_geo.joint,describe(host,larger).joint)
    assert p==128 and qualify(true_geo,describe(host,interpolate(host,larger,p)))
    assert not qualify(true_geo,describe(host,larger))
    assert common_ratio(Q(1),Q(5)) is None
    assert common_ratio(Q(2),Q(1)) is None
    different_val=Projection((b2,)*6,(a1,)*6)
    need_p=common_ratio(Q(1),describe(host,different_val).joint)
    assert need_p is not None
    assert not qualify(true_geo,describe(host,interpolate(host,different_val,need_p)))
    assert describe(host,inconsistent).joint==4
    assert exact_bf16_round(UNIT+UNIT//256)==UNIT
    assert exact_bf16_round((UNIT+UNIT//256)*GRID+1,GRID)==units(0x3f81)
    assert exact_bf16_round(1,2)==0 and exact_bf16_round(3,2)==2
    assert exact_bf16_round(-3,2)==-2
    negative('e521-invalid-or-nonfinite-BF16',lambda:units(0x7f80))
    negative('e521-feasible-common-nonextrapolating-ratio',lambda:interpolate(host,larger,257))
    zero=Projection((vec(),)+((neutral,)*5), (neutral,)*6)
    negative('e521-degenerate-host-slice',lambda:describe(zero,pure))

    rng=Random(521121)
    for _ in range(4096):
        left=rng.randrange(0,0x7f7f)
        a,b=round_reference(left),round_reference(left+1)
        blend=rng.randrange(257)
        exact=a+(b-a)*Q(blend,GRID)
        expected=a if blend<128 or (blend==128 and left%2==0) else b
        for polarity in (-1,1):
            n,d=(polarity*exact).as_integer_ratio()
            assert exact_bf16_round(n,d)==polarity*expected

    swapped=[Donor(f'larger-{i}',str(i+1),SHAPE,larger) for i in range(16)]
    state,row=select_unrelated(host,pure,swapped,host_id='interp-only',address='source',forbidden_families=set(),shape_key=SHAPE)
    assert row['unscaled_available']==0 and row['common_ratio_available']==16 and state[1]==128
    preferred=Projection((vec((0,1),(2,1)),)*6,(vec((0,1),(2,1)),)*6)
    swapped[-1]=Donor('unit','unrelated',SHAPE,preferred)
    state,row=select_unrelated(host,pure,swapped,host_id='interp-only',address='source',forbidden_families=set(),shape_key=SHAPE)
    assert state[0].family=='unit' and state[1]==GRID and row['unscaled_available']==1
    swapped[-2]=Donor('preserved-fact','source',SHAPE,preferred)
    swapped[-3]=Donor('wrong-shape','unknown','foreign-shape',preferred)
    swapped[-4]=Donor('same-family','unknown',SHAPE,preferred)
    guarded,survey=select_unrelated(host,pure,swapped,host_id='interp-only',address='source',
                                  forbidden_families={'same-family'},shape_key=SHAPE)
    assert survey['different_address_and_shape']==13 and guarded[0].family=='unit'
    assert survey['unscaled_available']==1
    negative('e521-exact-independent-16-donor-opportunities',
             lambda:select_unrelated(host,pure,swapped[:-1]+[swapped[0]],host_id='dup',address='source',
                                     forbidden_families=set(),shape_key=SHAPE))
    return {'exact_directed_halfway_checks':8192,'shared_ratio_numerator':p,'denominator':GRID,
            'channel_incompatibility_rejected':True,'unscaled_priority_verified':True,
            'address_shape_family_exclusions_verified':True,'duplicate_family_rejected':True}


def loss(projected, query_address, label):
    # Actual K and V remain attached to their original source record. No neuron semantics assumed.
    raw=[5*(k[query_address]/UNIT) for k in projected.key]
    unnorm=[exp(x-max(raw)) for x in raw]
    read=sum(w*(v[query_address]/UNIT) for w,v in zip(unnorm,projected.value,strict=True))/sum(unnorm)
    return log1p(exp(-6*label*read))


def pointer_fixture():
    rng=Random(521143)
    totals={'raw_restore':0.,'matched_sham_specific_restore':0.,'raw_disrupt':0.,
            'sham_disrupt':0.,'evidence_preserving_control_disruption':0.,'auxiliary_sham_injury':0.}
    position_counts=[0]*6
    valid=0
    for i in range(64):
        active=i%6
        position_counts[active]+=1
        clean_address,host_address,distractor=rng.sample(range(7),3)
        clean_value=rng.choice((-1,1))
        corrupted=records(host_address,rng.choice((-1,1)),8,active=active)
        true=records(clean_address,clean_value,8,active=active)
        retain=records(clean_address,clean_value,9,active=active)
        prefix=f'generated-{i}'
        candidates=[Donor(f'{prefix}-{j}',str(distractor),SHAPE,
                          records(distractor,rng.choice((-1,1)),8,active=active)) for j in range(16)]
        choice,count=select_unrelated(corrupted,true,candidates,host_id=prefix,address=str(clean_address),
                                     forbidden_families={prefix+'-auth',prefix+'-host'},shape_key=SHAPE)
        rev,_=select_unrelated(corrupted,true,list(reversed(candidates)),host_id=prefix,address=str(clean_address),
                              forbidden_families=set(),shape_key=SHAPE)
        assert count['unscaled_available']==16 and choice==rev and choice[1]==GRID
        assert choice[0]==min(candidates,key=lambda a:ordering(prefix,a.family))
        preserve,removal,unrelated=map(lambda x:describe(true,x),(retain,corrupted,choice[2]))
        assert preserve==removal==unrelated and qualify(removal,preserve)
        assert interpolate(corrupted,corrupted,GRID)==corrupted
        assert interpolate(true,true,GRID)==true
        edited=choice[2]
        base,clean,sham=[loss(x,clean_address,clean_value) for x in (corrupted,true,edited)]
        conserved=loss(retain,clean_address,clean_value)
        assert base==sham and clean==conserved and base-clean>.50
        totals['raw_restore']+=base-clean
        totals['matched_sham_specific_restore']+=sham-clean
        totals['raw_disrupt']+=base-clean
        totals['sham_disrupt']+=sham-clean
        totals['evidence_preserving_control_disruption']+=conserved-clean
        totals['auxiliary_sham_injury']+=loss(edited,7,1)-loss(corrupted,7,1)
        valid+=1
    assert valid==64 and totals['auxiliary_sham_injury']==0
    return {'generated_pointer_cases':valid,'six_slot_position_counts':position_counts,'all_unscaled':True,
            'mean_losses':{k:round(v/valid,12) for k,v in totals.items()}}


if __name__=='__main__':
    src=Path(__file__).resolve().parent/'PROSPECTIVE_E521.md'
    assert sha256(src.read_bytes()).hexdigest()==PROSPECT
    print(json.dumps({'study':'kam-e521-native-donor-sham-generated-v1','generated_only':True,
                      'symbolic_examples':analytical_examples(),'rounding_and_admission':interpolation_checks(),
                      'pointer':pointer_fixture()},sort_keys=True,separators=(',',':'),allow_nan=False))
