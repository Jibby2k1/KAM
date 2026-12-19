"""Independent check of a synthetic example, Python 3.9+ with no dependency."""
from decimal import Decimal as D, getcontext
from fractions import Fraction as F
from pathlib import Path
import csv

getcontext().prec = 52
def check(ok, note):
    if not ok:
        raise ValueError(note)

def decimal(v):
    return D(v.numerator) / D(v.denominator)

# Compute the trace from each matrix product separately.
def trace_square(a):
    indices = range(len(a))
    product = [[sum(a[i][m]*a[m][j] for m in indices) for j in indices]
               for i in indices]
    return sum(product[i][i] for i in indices)

def kernel(pair):
    return [[F(i==j) + F(pair[i]==j,2) for j in rows] for i in rows]

def matrix_score(K, t):
    a = [[decimal(z)/4 for z in row] for row in K]
    joint = [[a[i][j] * (-t*decimal(gap[i][j])/2).exp() for j in rows]
             for i in rows]
    return trace_square(a).ln()-trace_square(joint).ln()

def formula(label, k):
    sim = k if label=="Even" else (1+k**4)/2
    return -((4+sim)/5).ln()

def close(a,b,msg,eps=D('1e-46')):
    check(abs(a-b)<eps,msg)

rows = range(4)
p = [(1-F(z,10),F(z,10)) for z in (1,4,4,7)]
r = [(1-a, -b) for a,b in p]
gap = [[sum((u-v)**2 for u,v in zip(i,j)) for j in r] for i in r]
dot = [[sum(u*v for u,v in zip(i,j)) for j in r] for i in r]
lo,hi=D(0),D(1)
for _ in range(185):
    k = (lo+hi)/2
    if k**3+k**2+k-1<0:
        lo=k
    else:
        hi=k
root=(lo+hi)/2
cases = [('broad',D(7)/8),('tie',root),('narrow',D(1)/4)]
for name,k in cases:
    t=-k.ln()/D('.18')
    print(name,'k',round(k,15),'t',round(t,15),'width',round(1/t.sqrt(),15))
    a,b = [formula(label,k) for label in ('Even','Split')]
    print('scores',round(a,12),round(b,12))
    if name=='tie': close(a,b,'reversal root')
    else: check((a<b if name=='broad' else b<a),'reversal sign')
    close(k**4-2*k+1,(k-1)*(k**3+k**2+k-1),'quartic factorization')
csvfile=Path(__file__).resolve().with_name('checks.csv')
with csvfile.open() as source:
    table=csv.DictReader(source)
    check(table.fieldnames==['rule','slope_t','alignment','broad_nats','narrow_nats','log_gain_nats'],'table header')
    entries=list(table)
    check([row['rule'] for row in entries]==['Even','Split'] and all(None not in row for row in entries),'table rows')
    reference={row['rule']:row for row in entries}
results=[]
for label,pair in [('Even',[1,0,3,2]),('Split',[3,2,1,0])]:
    K=kernel(pair)
    norm=trace_square(K)
    w=[[v**2/norm for v in row] for row in K]
    check(norm==5 and all(sum(w[i])==sum(w[j][i] for j in rows)==F(1,4)
                          and w[i][i]==F(1,5) for i in rows),'margins')
    def average(Q):
        return sum(w[i][j]*Q[i][j] for i in rows for j in rows)
    slope,align=average(gap),average(dot)
    close(matrix_score(K,D(0)),D(0),'origin')
    close(matrix_score(K,D('1e-19'))/D('1e-19'),decimal(slope),'difference quotient',D('1e-20'))
    grid = [(D(i)/100)**-2 for i in range(15,151)] + [-k.ln()/D('.18') for _,k in cases]
    errors=[abs(matrix_score(K,t)-formula(label,(-t*D('.18')).exp())) for t in grid]
    check(max(errors)<D('1e-47'),'trace disagreement')
    print(label,'slope',slope,'alignment',align,'max trace error',max(errors))
    total=D(0)
    for i,j in enumerate(pair):
        weights=[decimal(a)*decimal(b).exp() for a,b in zip(p[i],r[j])]
        q=weights[0]/sum(weights)
        g=q.ln()-decimal(p[i][0]).ln()
        direct=-(decimal(p[i][0])+decimal(p[i][1])*(-2*decimal(p[j][1])).exp()).ln()
        close(g,direct,'forecast gain')
        total+=g
        print(' ',i+1,'<-',j+1,round(q,10),round(g,10))
    print(label,'mean gain',round(total/4,14))
    for key,actual in zip(('slope_t','alignment','broad_nats','narrow_nats','log_gain_nats'),
                          (decimal(slope),decimal(align),formula(label,D(7)/8),formula(label,D(1)/4),total/4)):
        close(actual,D(reference[label][key]),key+' table',D('1e-15'))
    results.append((slope,align,total/4))
a,b=results
check(a[0]-b[0]==-2*(a[1]-b[1]),'matched slope')
check(a[2]>b[2],'forecast ordering')
print('PASS. Exact margins and slope contrast, 278 trace evaluations, eight log gains and ten aggregate entries.')
