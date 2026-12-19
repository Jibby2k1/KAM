"""Exact rational check of every permutation in a four-row example."""
from fractions import Fraction as Q
from itertools import permutations
from math import factorial

labels = [1, 1, 0, 0]
y = [(Q(v), Q(1-v)) for v in labels]
p = [(Q(v, 8), 1-Q(v, 8)) for v in [7, 3, 5, 1]]
groups = [0, 0, 1, 2]
idx = range(4)
perms = list(permutations(idx))
assert len(perms) == factorial(4)
weights = [[99, 8, 2, -1], [7, 99, 0, 1], [3, -1, 99, 1], [1, 0, 2, 99]]
def dot(u,v):
    return sum(a*b for a,b in zip(u,v))
def diff(x,y):
    return [tuple(a-b for a,b in zip(u,v)) for u,v in zip(x,y)]
def avg(z):
    return sum(z, Q(0))/len(z)
def center(z):
    return [tuple(avg(u) for u in zip(*z))]*len(z)
def shuffle(z,s):
    return [z[i] for i in s]
def corr(z):
    return avg([dot(v,v) for v in z])/(len(z)-1)

edges = [(i,j,weights[i][j]) for i in idx for j in idx if i!=j and groups[i]!=groups[j]]
def score(z):
    return sum(w*dot(z[i],z[j]) for i,j,w in edges)
W = sum(w for _,_,w in edges)
x = diff(y,p)
assert all(v==0 for v in center(x)[0])
c = diff(y,center(y))
d = diff(center(y),p)
rows = [score(shuffle(x,s)) for s in perms]
labels_only = [score(diff(shuffle(y,s),p)) for s in perms]
assert avg(rows) == -W*corr(x)
assert avg(labels_only) == score(d)-W*corr(c)
assert avg(rows) != avg(labels_only)
assert avg([dot(u,v) for u in x for v in x]) == 0
assert avg([dot(x[i],x[j]) for i in idx for j in idx if i!=j]) == -corr(x)
assert {avg([dot(x[s[i]],x[s[j]]) for s in perms]) for i,j,_ in edges} == {-corr(x)}
t = diff(y,[p[0]]*4)
assert avg([score(shuffle(t,s)) for s in perms]) == W*(dot(center(t)[0],center(t)[0])-corr(c))
assert avg([r+W*corr(x) for r in rows]) == 0
assert avg([r-score(d)+W*corr(c) for r in labels_only]) == 0
print('n = 4, all',len(perms),'permutations. Fixed off-diagonal weight sum',W)
print('Distinct whole-residual pair mean',-corr(x),'vs independent pair mean 0')
print('Whole-residual mean score',avg(rows))
print('Label-only mean score',avg(labels_only),'= fixed forecast term',score(d),'minus',W*corr(c))
print('Both corrected means exactly zero. All checks passed.')
