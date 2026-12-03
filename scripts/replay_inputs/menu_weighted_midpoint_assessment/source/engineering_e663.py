"""Exact E663 prospective engineering checks. No model or source-role inputs."""

from fractions import Fraction as Q
from hashlib import sha256
from pathlib import Path
import json

ROOT=Path(__file__).resolve().parent
HARD_ASSESS=8192
HARD_COMMISSION=416
ASSESS_FIXED=2720
WEIGHTED_MAX=5472
APP_S=1800
RESERVE=Q(5,4)
MAX_ZIP=2**19
PINNED={
    'e659-historical-analog.safe.json':'9fbfd9a30d906d46553fbfafa1cb4964379fce7b6d71efa91453fb03f66ac60d',
    'e662-generated-timing.safe.json':'10da3d4b32b324fe5eeb17cddc0c908be1a6cabae24b24221ae8f54a573c2466',
    'e662-generated-census.safe.json':'086ac7721d5a8ea651b00a818edee65d22cf8d4a448006236facec46501ae6a7',
}


def pinned(name):
    raw=(ROOT/name).read_bytes()
    if sha256(raw).hexdigest()!=PINNED[name]:
        raise ValueError('prior-safe-evidence-digest')
    return json.loads(raw,parse_float=Q)


def basis_weights(members,b):
    if type(b) is not int or not 0<=b<=254 or type(members) not in (tuple,list) or not 1<=len(members)<=b+1:
        raise ValueError('basis-exponent-or-group-count')
    seen=0
    previous=-1
    weights=[]
    for blob in members:
        if type(blob) is not bytes or len(blob)!=32:
            raise ValueError('bitmap-width')
        word=int.from_bytes(blob,'little')
        if not 0<word<1<<(b+1) or word&seen:
            raise ValueError('bitmap-nonempty-disjoint-contained')
        current=(word&-word).bit_length()-1
        if current<=previous:
            raise ValueError('canonical-merged-group-order')
        previous=current
        seen|=word
        numerator=word&1
        while word>1:
            i=word.bit_length()-1
            numerator+=1<<(b-i)
            word^=1<<i
        weights.append(numerator)
    if seen!=(1<<(b+1))-1 or sum(weights)!=1<<b:
        raise ValueError('complete-binary-basis-weight-normalization')
    return tuple(weights)


def decode_word(w):
    if type(w) is not int or not 0<=w<65536:
        raise ValueError('invalid-bf16-word')
    e=(w>>7)&255
    if e==255:
        raise ValueError('nonfinite-bf16-word')
    a=w&127
    if e:
        a=(a+128)<<(e-1)
    return -a if w&0x8000 else a


def exact_margin(words,members,b):
    weights=basis_weights(members,b)
    if len(words)!=len(weights):
        raise ValueError('score-weight-cardinality')
    return Q(sum(n*(decode_word(a)-decode_word(d)) for n,(a,d) in zip(weights,words,strict=True)),
             1<<(133+b))


def call_plan(role,count):
    if type(count) is not int or count<0:
        raise ValueError('whole-call-count')
    if role=='commissioning' and count==0:
        return {'capture_b8':128,'technical_b8':160,'raw_score_b8':128,'weighted_score_b8':0,
                'total':HARD_COMMISSION,'hard_cap':HARD_COMMISSION}
    if role=='assessment' and 256<=count<=WEIGHTED_MAX:
        return {'capture_b8':256,'technical_b8':160,'raw_score_b8':2304,'weighted_score_b8':count,
                'total':ASSESS_FIXED+count,'hard_cap':HARD_ASSESS}
    raise ValueError('complete-role-budget')


def payload_bound(t):
    if type(t) is not int or not 256<=t<=WEIGHTED_MAX:
        raise ValueError('exact-support-count')
    return 9*128*32*2+t*16*2+257*8+256*2+t*32+4096


def check_format():
    mask=lambda a:int(a).to_bytes(32,'little')
    static=(mask(1),)
    assert basis_weights(static,0)==(1,)
    assert exact_margin(((0x3f80,0xbf80),),static,0)==2
    merged=tuple(map(mask,(0b1001,0b0010,0b0100)))
    assert basis_weights(merged,3)==(2,4,2)
    values=((0x7f7f,0xff7f),(0x8001,0),(0x8000,0))
    assert exact_margin(values,merged,3)==Q(255)*2**119-Q(1,1<<134)
    # At the finite BF16 exponent limit the exact denominator has 255 bits.
    edge=(mask(1+sum(1<<j for j in range(2,255))),mask(2))
    assert basis_weights(edge,254)==(1<<253,1<<253)
    bad=(
        lambda:basis_weights((mask(1),mask(1)),2),
        lambda:basis_weights((mask(2),mask(5)),2),
        lambda:basis_weights((mask(4),),1),
        lambda:basis_weights((mask(1),),1),
        lambda:basis_weights((bytes(31),),0),
        lambda:exact_margin(((0x7f80,0),),static,0),
        lambda:exact_margin((),static,0),
        lambda:call_plan('assessment',5473),
        lambda:call_plan('commissioning',1),
    )
    for fn in bad:
        try:
            fn()
        except ValueError:
            pass
        else:
            raise AssertionError('invalid-engineering-contract-admitted')
    return len(bad)


def milli_up(x):
    v=1000*x
    return -(-v.numerator//v.denominator)


def make_receipt():
    source=pinned('e662-generated-census.safe.json')
    gen=pinned('e662-generated-timing.safe.json')
    legacy=pinned('e659-historical-analog.safe.json')
    regenerated=source['support_scope']['binary-after-merging']
    observed=regenerated['exact_total_b8']
    histogram=regenerated['histogram']
    assert sum(int(key)*value for key,value in histogram.items())==observed
    assert sum(histogram.values())==256 and not regenerated['separate_2432_b8_gate']
    assert all(v['band_groups']==v['binary_max_pass_groups']==1024 for v in source['radius_scope'].values())
    generated=call_plan('assessment',observed)
    capacity=call_plan('assessment',WEIGHTED_MAX)
    assert capacity['total']==HARD_ASSESS and payload_bound(WEIGHTED_MAX)<MAX_ZIP
    assert call_plan('commissioning',0)['total']==HARD_COMMISSION
    fixed=legacy['fixed_analog_with_render_s']+gen['elapsed_s']
    historical=legacy['aggregate_old_edited_plus_reduce_b8_s']
    analog=lambda calls:RESERVE*(fixed+calls*historical)
    expected={'scope':'generated and historical engineering analog only; no physical qualification',
              'study':'kam-e663-bf16-weighted-midpoint-ray-v1','source_roles_opened':0,'model_calls':0,
              'upstream_safe_sha256':PINNED,'generated_merged_weighted_states':observed,
              'predicted_count_if_same_support':generated,'hard_count_plan':capacity,
              'commissioning_count_plan':call_plan('commissioning',0),
              'unused_weighted_calls_vs_generated':WEIGHTED_MAX-observed,
              'maximum_compact_with_4096_bytes_zip_overhead':payload_bound(WEIGHTED_MAX),
              'max_compact_bytes':MAX_ZIP,'canonical_weight_word_fixture_negative_controls':check_format(),
              'exact_expected_centroid_and_largest_radius_upstream_all_menu_groups':2048,
              'generated_analog_application_ms_outward':milli_up(analog(generated['total'])),
              'hard_cap_historical_analog_ms_outward':milli_up(analog(capacity['total'])),
              'unreserved_hard_cap_analog_remaining_ms_conservative':int(1000*(Q(APP_S)/RESERVE-fixed-capacity['total']*historical)),
              'new_physical_weighted_preparation_and_latency_unmeasured':True}
    return expected


if __name__=='__main__':
    print(json.dumps(make_receipt(),sort_keys=True,separators=(',',':')))
