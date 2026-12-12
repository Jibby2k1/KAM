from copy import copy
from score_patch import score_patch
import torch as t

def hybrid(table,reader):
 # Give the copy its own module dictionary. Child modules are read-only.
 out=copy(reader)
 out._modules=reader._modules.copy()
 out.embed=table.embed
 return out

def credits(pref):
 # Last two dimensions are table and reader, with current first.
 cc,cd,dc,dd=pref.reshape(*pref.shape[:-2],4).unbind(-1)
 return t.stack([((cc-dc)+(cd-dd))/2,((cc-cd)+(dc-dd))/2,cc-cd-dc+dd],-1)

@t.no_grad()
def geometry(model,ids):
 e=t.nn.functional.normalize(model.embed.weight[ids].double(),dim=1)
 return t.stack([e@e.T,e@t.roll(e,38,1).T])

@t.no_grad()
def crossed(models,x,mask):
 vals=[]
 for a in range(2):
  for b in range(2):
   m=hybrid(models[a],models[b])
   scores,errs=score_patch(m,x,mask)
   vals.append(scores[...,0])
 return t.stack(vals).reshape(2,2,2,2,*x[:,:-1].shape)
