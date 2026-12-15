from row import project_row,gain
import torch as t
def edits(x,y):
 beta,kl=project_row(x,y)
 lag=t.cat([t.ones_like(beta[:,:1]),beta[:,:-1]],1)
 return [x,y,beta*x,y-(beta-1)*x,lag*x],beta.squeeze(-1),kl

def position(x,y):
 z,b,g=edits(x,y)
 h=x.log_softmax(-1)
 entropy=-(h.exp()*h).sum(-1)
 return z,t.cat([b[...,None],entropy[...,None],g],-1)

def batch(x,y,labels,stats):
 z,info=position(x,y)
 xv,xi=x.topk(2);yv,yi=y.topk(2)
 tie=(xv[...,0]==xv[...,1])|(yv[...,0]==yv[...,1])
 flip=(xi[...,0]!=yi[...,0])&~tie
 a=x.argmax(-1)==labels
 b=y.argmax(-1)==labels
 assert t.equal(x.argmax(-1),z[2].argmax(-1)) and t.equal(x.argmax(-1),z[4].argmax(-1))
 c=t.stack([tie,flip,flip&b,flip&a,flip&~a&~b,tie&b,tie&a],-1).sum(1)
 v=t.cat([stats(w,labels) for w in z],-1)
 gains=t.stack([gain(x,w,labels) for w in z[1:]],2).mean(1)
 return v,c,gains,info
