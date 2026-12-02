"""Independently solve rational ridge systems before and after one feature move."""
from fractions import Fraction as Q
from random import Random
import json


def dot(x,y):
    return sum(a*b for a,b in zip(x,y,strict=True))


def add(x,y):
    return [a+b for a,b in zip(x,y,strict=True)]


def sub(x,y):
    return [a-b for a,b in zip(x,y,strict=True)]


def scale(s,x):
    return [s*a for a in x]


def matvec(a,x):
    return [dot(row,x) for row in a]


def normal(n,rows,labels,penalty):
    a=[[penalty*int(i==j)+sum(r[i]*r[j] for r in rows) for j in range(n)] for i in range(n)]
    b=[sum(r[i]*y for r,y in zip(rows,labels,strict=True)) for i in range(n)]
    return a,b


def solve(a,b):
    # Exact pivot elimination. The observed positive pivots check SPD for
    # these symmetric finite rational examples, including rank-deficient X.
    n=len(a)
    z=[[Q(v) for v in row]+[Q(y)] for row,y in zip(a,b,strict=True)]
    assert all(a[i][j]==a[j][i] for i in range(n) for j in range(n))
    for j in range(n):
        diagonal=z[j][j]; assert diagonal>0
        z[j]=scale(1/diagonal,z[j])
        for i in range(n):
            if i!=j:
                z[i]=sub(z[i],scale(z[i][j],z[j]))
    assert [r[:-1] for r in z]==[[int(i==j) for j in range(n)] for i in range(n)]
    result=[row[-1] for row in z]
    assert matvec(a,result)==b
    return result


def forced(h,u,y,w):
    return sub(scale(y-dot(h,w),u),scale(dot(u,w),add(h,u)))


def refit_trial(rows,labels,penalty,i,u):
    n=len(u); h=rows[i]; y=labels[i]
    initial,b=normal(n,rows,labels,penalty)
    changed=list(rows); changed[i]=add(h,u)
    afterward,b1=normal(n,changed,labels,penalty)
    assert b1==add(b,scale(y,u))
    assert afterward==[[initial[j][k]+changed[i][j]*changed[i][k]-h[j]*h[k] for k in range(n)] for j in range(n)]
    w=solve(initial,b); refit=solve(afterward,b1)
    delta=sub(refit,w); f=forced(h,u,y,w)
    assert matvec(afterward,delta)==f and delta==solve(afterward,f)
    assert (w==refit)==(f==[0]*n)
    for t in (Q(-2,3),Q(0),Q(1,5),Q(2)):
        directional=sub(scale(y-dot(h,w),u),scale(dot(u,w),h))
        polynomial=sub(scale(t,directional),scale(t*t*dot(u,w),u))
        assert forced(h,scale(t,u),y,w)==polynomial
    return w,refit


def main():
    rng=Random(64021); exact=0; rank_deficient=0; prefix_pairs=0
    q=lambda:Q(rng.randint(-6,7),rng.randint(1,5))
    for n in range(1,6):
        for rep in range(28):
            count=1+rng.randrange(6)
            a=[q() for _ in range(n)]
            easy=rep%4==0
            rows=[scale(q(),a) if easy else [q() for _ in range(n)] for _ in range(count)]
            labels=[q() for _ in rows]; penalty=Q(rng.randint(1,5),rng.randint(1,7))
            moved=rng.randrange(count); direction=[q() for _ in range(n)]
            refit_trial(rows,labels,penalty,moved,direction)
            exact+=1; rank_deficient+=int(count<n or (easy and n>1))
            other_rows=rows+[[q() for _ in range(n)] for _ in range(3)]
            other_labels=labels+[q() for _ in range(3)]
            future_rows=rows+[[q()*9 for _ in range(n)] for _ in range(4)]
            future_labels=labels+[q()-23 for _ in range(4)]
            for k in (0,count//2,count):
                x=normal(n,other_rows[:k],other_labels[:k],penalty)
                y=normal(n,future_rows[:k],future_labels[:k],penalty)
                assert x==y and solve(*x)==solve(*y)
                if k==0:
                    assert solve(*x)==[0]*n
                prefix_pairs+=1
    w,changed=refit_trial([[Q(1),Q(0)],[Q(1),Q(0)]],[Q(1),Q(2)],Q(1),0,[Q(0),Q(2)])
    assert w==changed==[1,0]
    # Merely writing a row outside its true origin can lose definiteness.
    assert Q(1)+Q(0)**2-Q(2)**2<0
    print(json.dumps({'generated_only':True,'feature_dimension_range':[1,5],
        'exact_replacement_trials':exact,'rank_deficient_old_designs_at_least':rank_deficient,
        'exact_polynomial_force_instances':4*exact,'equal_prefix_gram_rhs_and_refit_checks':prefix_pairs,
        'nonzero_orthogonal_drift_at_zero_old_residual_preserves_weights':True,
        'unrepresented_row_can_destroy_SPD':True},sort_keys=True,separators=(',',':')))


if __name__=='__main__':
    main()
