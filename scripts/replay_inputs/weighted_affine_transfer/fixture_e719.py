"""Exact rational controls for the conditioned projection and transmission certificate."""
from fractions import Fraction as Q
from itertools import product
import json


def add(x, y):
    return tuple(a+b for a,b in zip(x,y,strict=True))


def sub(x, y):
    return tuple(a-b for a,b in zip(x,y,strict=True))


def mul(s, x):
    return tuple(s*a for a in x)


def dot(x, y):
    return sum(a*b for a,b in zip(x,y,strict=True))


def sq(x):
    return dot(x,x)


def project(basis, x):
    for i,b in enumerate(basis):
        assert sq(b)>0 and all(dot(b,c)==0 for c in basis[:i])
    return tuple(sum(dot(b,x)*b[i]/sq(b) for b in basis) for i in range(len(x)))


def weighted2(x):
    return tuple(Q(c,2) for c in x)


def rotate_controls():
    results=0
    for m,n,scale,hdrift in product(range(2,10), range(1,5), [Q(1,2),Q(1,4)], [Q(-1,10),Q(1,25)]):
        a,b=Q(m*m-n*n,m*m+n*n),Q(2*m*n,m*m+n*n)
        assert a*a+b*b==1
        co,si=a*a-b*b,2*a*b
        x=((Q(1),Q(0),Q(0)),(Q(0),scale,Q(0)))
        y=(x[0],(Q(0),scale*co,scale*si))
        eta=2*scale*abs(b)
        assert sq(sub(x[1],y[1]))==eta*eta
        # The singular-value floor for each design is scale. The realized projection difference
        # has squared action sin(theta)^2 on each axis in the rotating plane.
        actual=si*si
        axes=((Q(0),Q(1),Q(0)),(Q(0),Q(0),Q(1)))
        z=[sub(project(x,i),project(y,i)) for i in axes]
        assert sq(z[0])==sq(z[1])==actual and dot(z[0],z[1])==0
        gamma=min(Q(1),eta/scale)
        assert actual<=gamma*gamma
        h=(Q(0),Q(3),Q(4))
        k=mul(1+hdrift,h)
        r=sub(h,project(x,h))
        t=sub(k,project(y,k))
        dh=5*abs(hdrift)
        change=dh+5*gamma
        assert sq(sub(r,t))<=change*change
        assert abs(sq(r)-sq(t))<=(5+sq(k)/((1+hdrift)*5))*change
        u=lambda q:q[2]
        v=lambda q:2*q[2]
        assert abs(u(r)-v(t))<=5+2*change
        results+=1
    return results


def radial_near_rank():
    eps=Q(1,1024)
    ones=(1,1,1,1)
    walsh_a=(1,1,-1,-1)
    walsh_b=(1,-1,1,-1)
    walsh_c=tuple(a*b for a,b in zip(walsh_a,walsh_b,strict=True))
    strong=add(walsh_a,walsh_b)
    weak_x=mul(eps,walsh_c)
    weak_y=mul(eps,sub(walsh_a,walsh_b))
    x=tuple(map(weighted2,(ones,strong,weak_x)))
    y=tuple(map(weighted2,(ones,strong,weak_y)))
    h=weighted2(tuple(-(k*k+w*w) for k,w in zip(strong,weak_x,strict=True)))
    k=weighted2(tuple(-(k*k+w*w) for k,w in zip(strong,weak_y,strict=True)))
    r=sub(h,project(x,h))
    t=sub(k,project(y,k))
    w=weighted2(walsh_c)
    assert sq(w)==1 and project(x,w)==w and sq(project(y,w))==0
    assert sq(sub(x[2],y[2]))==3*eps*eps
    assert sq(sub(h,k))==5*eps**4
    assert sq(r)==0 and t==mul(-2+2*eps*eps,w)
    assert abs(dot(w,sub(r,t)))==2-2*eps*eps
    assert dot(x[0],sub(r,t))==dot(x[1],sub(r,t))==0
    assert min(map(sq,x))==eps*eps and min(map(sq,y))==2*eps*eps
    return {
        "epsilon":str(eps),"fixed_slot_count":4,
        "design_operator_drift_squared":str(3*eps**2),
        "weighted_radial_energy_input_drift_squared":str(5*eps**4),
        "projection_gap_at_unit_probe":str(1),
        "left_residual_squared":str(sq(r)),
        "right_residual_squared":str(sq(t)),
        "same_walsh_value_transmission_change":str(abs(dot(w,sub(r,t)))),
        "both_common_affine_value_directions_erase_change":True,
    }


def normalized_direction_control():
    x,y=(Q(3),Q(4)),(Q(5),Q(12))
    assert sq(x)==25 and sq(y)==169
    dx=sub(mul(Q(1,5),x),mul(Q(1,13),y))
    assert 65*sq(dx)==sq(sub(x,y))-(5-13)**2
    assert sq(dx)<=sq(sub(x,y))/25
    return str(sq(dx))


def main():
    print(json.dumps({"study":"kam-e719-weighted-affine-transfer-v1",
                      "rational_rotation_residual_write_cases":rotate_controls(),
                      "normalized_direction_difference_squared":normalized_direction_control(),
                      "near_rank_loss_radial_bank":radial_near_rank()},
                     sort_keys=True,indent=2))


if __name__=="__main__":
    main()
