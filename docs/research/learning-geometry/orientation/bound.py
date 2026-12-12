"""Exact rational moment calculations for a unit-amplitude orientation estimate."""
from fractions import Fraction as F
from math import comb

def moment(k):
    return (F(3,2)**(k+1)-F(1,2)**(k+1))/(k+1)

m=moment(2)
mu=6*m*m-2*moment(4)
var=sum(comb(4,i)*moment(2*i)*moment(8-2*i) for i in range(5))-mu**2
phase=var/(16384*mu**2)

if __name__=="__main__":
    assert mu==F(241,60) and var==F(171859,6300)
    print("Fourth harmonic magnitude",mu,"complex variance",var)
    print("Upper bound on mean squared phase leakage",phase,float(phase))
    for k in [F(1),F(4)]:
        b2=(moment(4)*(k**4+k**(-4))-2*m*m)/4
        print("Stretch", k, "E[B²]", b2, "mn upper bound",float(125*(b2+m*m)*phase))
