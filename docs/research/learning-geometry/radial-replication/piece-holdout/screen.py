import numpy as np
from pathlib import Path
import hashlib
seen=set()
def segments(z):
 for row in z:
  for i in range(120):yield hashlib.blake2b(row[i:i+32].tobytes(),digest_size=16).digest()
for source in ['xsum','arxiv']:
 x=np.load(source+'.npy').astype('<i4')
 for row in x:
  h=set(segments(row[None,:]))
  assert not seen.intersection(h)
  seen.update(h)
for source in ['news','med']:
 for part in ['fit','held']:
  path='../xradial-scale-v1/'+source+part+'.npy'
  assert not any(h in seen for h in segments(np.load(path).astype('<i4')))
  print(path,'verified disjoint')
for src in ['arxiv','c4']:
 assert not any(h in seen for h in segments(np.load('../xradial-domain-v1/'+src+'.npy').astype('<i4')))
 print(src,'old panel disjoint')
import json
for source in ['xsum','arxiv','bills','c4']:
 path='../xradial-online-v1/'+source+'.npy'
 assert not any(h in seen for h in segments(np.load(path).astype('<i4')))
 print(source,'online panel disjoint')
for src in ['xsum','arxiv']:
 meta=json.load(open(src+'.private'))
 assert len(meta)==len(set(x[1] for x in meta))==2048 and min(x[0] for x in meta)>=4096
 assert np.load(src+'.npy').shape==(2048,151)
 if src=='xsum':
  ids=set(x[2] for x in meta)
  assert len(ids)==2048 and not ids.intersection(x[2] for x in json.load(open('../xradial-online-v1/xsum.private')))
print('ID, row, digest and shape checks passed')
