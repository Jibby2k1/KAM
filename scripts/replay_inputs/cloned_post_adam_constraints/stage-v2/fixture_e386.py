"""Independently check the active-set solution and matched-control vectors."""
from itertools import product
from math import isclose, sqrt
from random import Random

from geometry_e386 import chord_coordinates, multipliers


def squared(a):
    return sum(x*x for x in a)


def dot(a, b):
    return sum(x*y for x, y in zip(a, b, strict=True))


def subtract(a,b):
    return tuple(x-y for x,y in zip(a,b,strict=True))


def main():
    verified, witnessed = 0, set()
    for a,b,c in product(range(-3,4), range(-3,4), (-.9,-.6,-.2,0.,.2,.6,.9)):
        l,m,branch = multipliers(a,b,c)
        witnessed.add(branch)
        margin_r = sqrt(1-c*c)
        normal, second = (1.,0.,0.), (c,margin_r,0.)
        solution = (-l-m*c,-m*margin_r,0.)
        assert min(l,m) >= -1e-10
        assert dot(solution,normal)+a <= 1e-10 and dot(solution,second)+b <= 1e-10
        assert abs(l*(dot(solution,normal)+a))+abs(m*(dot(solution,second)+b)) <= 1e-10
        # Move away from the nearest solution inside either constraint, and
        # independently along the common null direction in the third coordinate.
        for left,right,up in product((0.,.25,1.), (0.,.125,1.25), (-1.,0.,1.)):
            candidate = (solution[0]-left, solution[1]+(c*left-right)/margin_r, up)
            assert dot(candidate,normal)+a <= 1e-10 and dot(candidate,second)+b <= 1e-10
            assert squared(candidate)-squared(solution) + 1e-10 >= squared(subtract(candidate,solution))
            verified += 1
    assert witnessed == {"unchanged","first-only","second-only","both-active"}

    rng = Random(386137)
    for index in range(358):
        anchor = rng.uniform(1e-6,4.)
        x,y = (rng.uniform(-.5,2.) for _ in range(2))
        proposal = sqrt(x*x+y*y)*anchor
        chord = sqrt((x-1)**2+y*y)*anchor
        para, perp = chord_coordinates(anchor,proposal,chord)
        assert isclose(para,anchor*x,rel_tol=1e-10,abs_tol=1e-12)
        assert isclose(perp,abs(anchor*y),rel_tol=1e-9,abs_tol=1e-12)
    try:
        multipliers(1,1,-1.)
    except ValueError:
        pass
    else:
        raise RuntimeError("opposed normal treated as independent")
    print(f"E386 four exhaustive branches, {verified} feasible competitor checks, and 358 chord controls pass.")


if __name__ == "__main__":
    main()
