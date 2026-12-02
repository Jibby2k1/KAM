"""Independent exact rational comparisons and factorial worked examples."""
from fractions import Fraction as F
from itertools import product
import json


def reconstruct(center, half):
    return tuple(a+b for a,b in zip(center,half,strict=True)), tuple(a-b for a,b in zip(center,half,strict=True))


def split(first, second):
    return tuple((a+b)/2 for a,b in zip(first,second,strict=True)), tuple((a-b)/2 for a,b in zip(first,second,strict=True))


def strict_rank(first, second, left, right):
    return bool(all(first[a]>first[b] and second[b]>second[a] for a,b in product(left,right)))


def effects(table):
    p00,p01,p10,p11=map(F,table)
    center=((p10-p00)+(p11-p01))/2
    direction=((p01-p00)+(p11-p10))/2
    interaction=(p11-p01)-(p10-p00)
    assert center+direction==p11-p00
    assert interaction==(p11-p10)-(p01-p00)
    return dict(center=str(center),direction=str(direction),interaction=str(interaction),native_change=str(p11-p00))


def panel(c,d,A,B):
    rows=[]
    for i,j in product(range(2),repeat=2):
        x,y=reconstruct(c[i],d[j])
        assert split(x,y)==(c[i],d[j])
        raw=strict_rank(x,y,A,B)
        assert raw==all(d[j][a]-d[j][b]>abs(c[i][a]-c[i][b]) for a,b in product(A,B))
        rows.append(int(raw))
    return rows


def enumerate_scalar():
    possible=set()
    max_interaction=F(0)
    n=0
    for c0,c1,d0,d1 in product(tuple(F(x,2) for x in range(-4,5)),repeat=4):
        centers=((c0,F(0)),(c1,F(0)))
        dirs=((d0,F(0)),(d1,F(0)))
        rows=tuple(panel(centers,dirs,[0],[1]))
        possible.add(rows)
        max_interaction=max(max_interaction,abs(F(effects(rows)['interaction'])))
        n+=1
    assert n==6561 and len(possible)==14 and max_interaction==1
    assert {(1,0,0,1),(0,1,1,0)}.isdisjoint(possible)
    return {'exact_rational_inputs':n,'distinct_boolean_tables':len(possible),
            'max_absolute_interaction':str(max_interaction),'checkerboards_realized':0}


def run():
    centers=(tuple(map(F,(0,2,0))),tuple(map(F,(2,0,0))))
    dirs=(tuple(map(F,(1,3,0))),tuple(map(F,(3,1,0))))
    diagonal=panel(centers,dirs,[0,1],[2])
    offdiagonal=panel(centers,dirs[::-1],[0,1],[2])
    assert diagonal==[1,0,0,1] and offdiagonal==[0,1,1,0]
    a=effects(diagonal)
    b=effects(offdiagonal)
    assert a=={'center':'0','direction':'0','interaction':'2','native_change':'0'}
    assert b=={'center':'0','direction':'0','interaction':'-2','native_change':'0'}
    simple=panel(((F(0),F(0)),(F(2),F(0))),((F(1),F(0)),(F(0),F(0))),[0],[1])
    mean=[F(p+q,2) for p,q in zip(diagonal,simple,strict=True)]
    assert simple==[1,0,0,0] and effects(simple)['interaction']=='1'
    assert effects(mean)['interaction']=='3/2'
    # Match both desired strict margins while moving a nonexclusive row across top one.
    local_dir=tuple(map(F,(1,0,0)))
    low=reconstruct(tuple(map(F,(0,0,-2))),local_dir)
    high=reconstruct(tuple(map(F,(0,0,3))),local_dir)
    assert strict_rank(*low,[0],[1])==strict_rank(*high,[0],[1])==True
    expected=(0,1)
    top=lambda s:tuple(max(range(len(r)),key=lambda i:r[i]) for r in s)
    assert top(low)==expected and top(high)==(2,2)
    return {'generated_only':True,'scalar_exhaustive':enumerate_scalar(),'four_cell_order':['00','01','10','11'],
            'three_key_central_fields':[[str(x) for x in v] for v in centers],
            'three_key_half_direction_fields':[[str(x) for x in v] for v in dirs],
            'diagonal_checkerboard':{'passes':diagonal,'effects':a},
            'opposite_checkerboard':{'passes':offdiagonal,'effects':b},
            'mixed_cohort_bound_achieved':effects(mean)['interaction'],
            'same_strict_both_pass_with_top1_changed_by_outside_key':True,'native_source_or_scores_opened':False}


if __name__=='__main__':
    print(json.dumps(run(),ensure_ascii=True,sort_keys=True,separators=(',',':')))
