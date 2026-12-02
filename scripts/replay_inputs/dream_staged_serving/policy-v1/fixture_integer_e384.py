"""Exact BF16 representability, prefix parity and no-peek generated fixtures."""
from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
import json
from math import ldexp
from pathlib import Path
from random import Random
from struct import pack, unpack
import sys

import integer_stop_e384 as integer


HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "reference"
E371_POLICY = "391c301ecaf0ca067dc171700b7b8aad0f0e49f8efd1548186e8bf83cbf67a41"
E371_STAGE = "af6b022291a2f0bf9def03c10aa8d038a03b6313d25fd134719280669cf11902"
E359_PROOF = "73f7fb66473098d75629894f62487fe3f038923cb956cfb9fbff4a740d22919f"
assert sha256((REFERENCE/"policy_e371.py").read_bytes()).hexdigest() == E371_POLICY
assert sha256((REFERENCE/"E371_STAGE.sha256").read_bytes()).hexdigest() == E371_STAGE
assert sha256((REFERENCE/"ParityStoppingCertificate.lean").read_bytes()).hexdigest() == E359_PROOF
sys.path.insert(0,str(REFERENCE))
import policy_e371 as fraction
assert Path(fraction.__file__).resolve() == REFERENCE/"policy_e371.py"

RANDOM_SEED = 384193
PANELS = 8192
BETA = (F(1,4), F(1,3), F(1), F(37,29), F(4), F(2**367+73,2**368+227))
RADIUS = (None, F(0), F(1, 2**220), F(1, 192), F(1, 8), F(3, 7),
          F(1), F(1,17), F(7,3), F(17), F(2**361+501,2**362+399))
LOW_BITS = (0x8000,1,0x8001,127,0x807F,128,0x8080,129,0x8081)
LARGE_BITS = (0x7F7F,0xFF7F,0x7F7E,0xFF7E,0x7F00,0xFF00)
TINY = ldexp(1.,-133)
LARGEST = ldexp(255.,120)


def value_of(bits):
    return unpack(">f", pack(">I", bits << 16))[0]


def exact_decoded_units(bits):
    sign = -1 if bits >> 15 else 1
    exponent, mantissa = (bits >> 7) & 255, bits & 127
    assert exponent != 255
    return sign * (mantissa if exponent == 0 else (128 + mantissa) << (exponent - 1))


def expect_reject(operation, reason):
    try:
        operation()
    except ValueError as issue:
        assert str(issue)==reason,(str(issue),reason)
    else:
        raise AssertionError("unexpected integer policy acceptance")


def all_bf16_encodings():
    finite = 0
    nonfinite = 0
    for bits in range(1<<16):
        value = value_of(bits)
        if (bits>>7)&255 == 255:
            expect_reject(lambda:integer.bf16_units(value),"E384_expected_finite_bf16_scalar")
            nonfinite += 1
        else:
            units = integer.bf16_units(value)
            assert units == exact_decoded_units(bits)
            assert F(value)*integer.Q == units
            finite += 1
    assert (finite,nonfinite)==(65_280,256)
    assert not integer.bf16_units(0.0) and not integer.bf16_units(-0.0)
    assert integer.bf16_units(TINY)==1
    assert integer.bf16_units(LARGEST)==integer.MAX_BF16_UNITS
    return finite,nonfinite


def expected_prefix(views,beta,radius,count):
    field = tuple(map(sum, zip(*views[:count],strict=True)))
    if count==6:
        return fraction.first_max(field),6
    if radius is None:
        return None
    guess,normalizer=fraction.predicted(views[:3],beta)
    expected=tuple(x+(6-count)*p for x,p in zip(field,guess,strict=True))
    action=fraction.safe_winner(expected,6*radius*normalizer)
    return (action,count) if action is not None else None


def wrapped_integer(views,beta,radius,touched=None):
    def view(i):
        if touched is not None:
            touched.append(i)
        return views[i]
    state=integer.start((view(0),view(1),view(2)),beta,radius)
    while True:
        action=integer.decide(state)
        if action is not None:
            return action
        integer.append(state,view(state.views))


def test_panel(views,beta,radius):
    exact=tuple(tuple(F(x) for x in row) for row in views)
    touched_fraction=[]
    def getter(i):
        touched_fraction.append(i)
        return exact[i]
    expectation=fraction.act(getter,beta,radius)
    touched_integer=[]
    observed=wrapped_integer(views,beta,radius,touched_integer)
    assert observed==expectation
    assert touched_integer==touched_fraction==list(range(expectation[1]))
    state=integer.start(views[:3],beta,radius)
    for count in range(3,7):
        action=integer.decide(state)
        assert integer.decide(state)==action==expected_prefix(exact,beta,radius,count)
        exact_seen=tuple(map(sum,zip(*exact[:count],strict=True)))
        assert tuple(F(x,integer.Q) for x in state.totals)==exact_seen
        if count<6:
            assert integer.append(state,views[count]) is state
    return observed


def random_panels():
    rng=Random(RANDOM_SEED)
    via=Counter()
    winners=Counter()
    for panel in range(PANELS):
        treatment = panel%8
        if treatment<=1:
            rows=[]
            for _ in range(6):
                bits=[]
                for j in range(3):
                    sign=rng.randrange(2)
                    exponent=rng.randrange(255)
                    mantissa=rng.randrange(128)
                    bits.append((sign<<15) | (exponent<<7) | mantissa)
                rows.append(tuple(map(value_of,bits)))
        elif treatment==2:
            rows=[tuple(value_of(rng.choice(LOW_BITS)) for _ in range(3)) for _ in range(6)]
        elif treatment==3:
            rows=[tuple(value_of(rng.choice(LARGE_BITS+LOW_BITS)) for _ in range(3)) for _ in range(6)]
        elif treatment==4:
            rows=[tuple(ldexp(rng.randrange(-256,256),rng.randrange(-20,21)) for _ in range(3)) for _ in range(6)]
        elif treatment==5:
            rows=[tuple(rng.randrange(-64,65) for _ in range(3)) for _ in range(6)]
        elif treatment==6:
            # Tie-heavy, mixed signed zero at the exact margin edge.
            rows=[tuple(rng.choice((-0.,0.,TINY,-TINY)) for _ in range(3)) for _ in range(6)]
        else:
            symmetry=tuple(rng.choice((0.,1.,2.,-1.)) for _ in range(3))
            rows=[symmetry]*3+[tuple(rng.randrange(-3,4) for _ in range(3)) for _ in range(3)]
        beta,radius=rng.choice(BETA),rng.choice(RADIUS)
        w,stage=test_panel(rows,beta,radius)
        via[str(stage)]+=1
        winners[str(w)]+=1
    assert all(via[str(i)]>0 for i in (3,4,5,6))
    assert all(winners[str(i)]>0 for i in (0,1,2))
    return dict(sorted(via.items())),dict(sorted(winners.items()))


def explicit_edges():
    a=[(1.,0.,0.)]*6
    b=[(0.,1.,0.)]*6
    # At equality, an earlier provisional winner safely ties a later rival.
    assert test_panel(a,F(1),F(1))==(0,3)
    # At the same equality, a later provisional winner needs another view.
    assert test_panel(b,F(1),F(1))==(1,6)
    assert test_panel([(0.,0.,0.)]*3+[(7.,0.,0.)]*3,F(1),F(1))==(0,4)
    odd=[(2.,0.,0.),(4.,0.,0.),(0.,LARGEST,-LARGEST)]
    assert test_panel([(0.,0.,0.)]*3+odd,F(1),F(1))==(0,5)
    assert test_panel([(0.,-0.,0.)]*6,F(1),F(0))==(0,3)
    assert test_panel([(0.,-0.,0.)]*6,F(1),F(1,2**255))==(0,6)
    assert test_panel([(TINY,0.,-TINY)]*6,F(1),None)==(0,6)
    cancellation=[(LARGEST,-LARGEST,TINY),(-LARGEST,LARGEST,0.),(-0.,0.,-0.),
                  (LARGEST,LARGEST,-LARGEST),(-LARGEST,-LARGEST,LARGEST),(0.,-TINY,0.)]
    assert test_panel(cancellation,F(1),None)==(2,6)
    state=integer.start(a[:3],F(1),None)
    before=state.totals,state.views
    expect_reject(lambda:integer.append(state,(0.1,0.,0.)),"E384_logit_is_not_exact_bf16")
    assert before==(state.totals,state.views)
    expect_reject(lambda:integer.start(a[:2],F(1),None),"E384_expected_exactly_three_initial_views")
    expect_reject(lambda:integer.start(a[:3],F(1),0.1),"E384_expected_exact_rational_parameter")
    expect_reject(lambda:integer.start(a[:3],F(1),F(-1)),"E384_radius_must_be_nonnegative")
    expect_reject(lambda:integer.bf16_units(ldexp(1.,-134)),"E384_logit_is_not_exact_bf16")
    expect_reject(lambda:integer.bf16_units(1.+2.**-8),"E384_logit_is_not_exact_bf16")
    expect_reject(lambda:integer.bf16_units(ldexp(1.,128)),"E384_logit_is_not_exact_bf16")
    expect_reject(lambda:integer.bf16_units(True),"E384_expected_real_bf16_scalar")
    for view in a[3:]:
        assert integer.decide(state) is None
        integer.append(state,view)
    expect_reject(lambda:integer.append(state,a[0]),"E384_cannot_append_after_sixth_view")
    return True


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True,type=Path)
    args=parser.parse_args()
    assert integer.VIEW_ORDER==fraction.VIEW_ORDER
    finite,rejected=all_bf16_encodings()
    layout,winners=random_panels()
    assert explicit_edges()
    summary={"study":"kam-e384-integer-slope-margin-stop-v1","scope":"generated exact arithmetic only",
             "reference_E371_policy_sha256":E371_POLICY,"reference_E371_source_manifest_sha256":E371_STAGE,
             "reference_E359_proof_sha256":E359_PROOF,"finite_bf16_encodings_exact":finite,
             "nonfinite_bf16_encodings_rejected":rejected,"random_panel_seed":RANDOM_SEED,
             "generated_random_panels":PANELS,"prefixes_checked_per_generated_panel":4,
             "reference_decision_and_observed_view_counts_agreed":True,
             "explicit_tie_minimum_exponent_maximum_exponent_no_radius_and_invalid_cases":True,
             "synthetic_stopping_depth_counts":layout,"synthetic_winner_counts":winners,
             "native_inputs_scores_or_calibration_parameters_opened":False}
    payload=(json.dumps(summary,sort_keys=True,indent=2,allow_nan=False)+"\n").encode("ascii")
    with args.output.open("xb") as out:
        out.write(payload)
    print(sha256(payload).hexdigest())


if __name__=="__main__":
    main()
