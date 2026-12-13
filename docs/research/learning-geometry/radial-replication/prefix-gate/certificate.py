"""Two-group worked example, independent of model outcomes."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def calc(delta,eps=.02):
    w=.5+delta
    best=np.clip(2*w-.5,0,1)
    actual=np.log(.55)-w*np.log(.25+.5*best)-(1-w)*np.log(.75-.5*best)
    q=[]
    for x in (0,1):
        b=np.array([.6,.4])
        d=np.array([-1.,1.])
        score=(x-b)*d-np.abs(x-b)*eps-(b-.5)**2/np.minimum(.5*b,.5*(1-b))
        q.append(score.mean()-delta*np.ptp(score))
    return actual,np.minimum(*q)
d=np.linspace(0,.30,301)
y,z=calc(d)
assert (z<=y+1e-12).all()
assert abs(calc(.01)[1]-.03004)<1e-12
assert abs(calc(0)[0]-np.log(1.1))<1e-12
w=d+.5
for x in np.linspace(0,1,2001):
    assert ((np.log(.55)-w*np.log(.25+.5*x)-(1-w)*np.log(.75-.5*x))>=y-1e-12).all()
dark='#112e45'
fig,ax=plt.subplots(figsize=(10,5.5))
fig.subplots_adjust(top=.74,bottom=.26,left=.12,right=.96)
fig.text(.04,.90,'When does a guarantee run out?',weight='bold',color=dark,size=21)
fig.text(.04,.82,'Two constructed prefix groups   /   neural weights 60% and 40%   /   allowed slope error 0.02',color=dark,size=12)
ax.axhline(0,color=dark)
ax.fill_between(d*100,0,z,where=z>0,alpha=.18,color='#008474')
ax.plot(d*100,y,color='#087664',lw=3,label='Actual gain over the best fixed weight')
ax.plot(d*100,z,color='#ae441f',lw=2.5,ls='--',label='Guarantee under uncertainty')
ax.set(xlim=(0,30),ylim=(-.28,.12),xlabel='Increase in the first group’s share from 50% (percentage points)',ylabel='Nats saved per prediction')
ax.spines[:].set_visible(False);ax.tick_params(length=0,pad=7);ax.grid(alpha=.18)
ax.legend(loc='lower left',frameon=False)
fig.text(.04,.07,'The bound reaches zero near a four-point shift. In this example the gate keeps helping until a shift of about 21 points.',color=dark)
fig.savefig('certificate.png',dpi=160)
print(d[np.where(z<=0)[0][0]],d[np.where(y<=0)[0][0]])
