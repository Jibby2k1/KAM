"""The C kernel sees integers except for the exact dyadic rounding of frozen logits."""
import numpy as np, tempfile, subprocess, ctypes as ct, hashlib
from pathlib import Path
from fractions import Fraction as F
B=1<<15;D=1<<34;T=1<<32;U=1<<44
def tables():
 ln=np.empty((B+1,2),dtype='int64')
 # log(1+i/B)=2 atanh(i/(2B+i)). 12 terms give <1/T truncation error.
 assert 2*T*9 < 25*8*3**25
 for i in range(B+1):
  a=i;b=2*B+i;u=0
  for j in range(1,24,2):
   u+=(2*T*a)//(j*b)
   a*=i**2;b*=(2*B+i)**2
  ln[i]=[u,u+(13 if i else 0)]
 ex=np.empty((40*B+1,2),dtype='int64');ex[0]=[U,U]
 # Alternating Taylor bounds through orders 3 and 2 for exp(-1/B).
 den=6*B**3;q=den-6*B**2+3*B
 l=h=U
 for j in range(1,len(ex)):
  l=l*(q-1)//den;h=(h*q+den-1)//den
  ex[j]=[l,h]
 assert (ex[:,0]>=0).all() and (ex[:,1]<=U).all() and (ex[:,0]<=ex[:,1]).all()
 assert np.all(ln[1:,0]>ln[:-1,1])
 return ln,ex
class Enclose:
 def __init__(self):
  self.table,self.exp=tables()
  self.low2,self.high2=map(int,self.table[-1])
  with tempfile.TemporaryDirectory(dir='.') as p:
   fn=p+'/cert.dylib'
   subprocess.run(['clang++','-std=c++17','-Wall','-Wextra','-Werror','-O3','-fno-fast-math','-shared','-fPIC','bounded.cpp','-o',fn],check=True)
   lib=ct.CDLL(str(Path(fn).resolve()))
  I=ct.c_int64
  J=np.ctypeslib.ndpointer(dtype='int64',flags=['C_CONTIGUOUS','ALIGNED'])
  Z=np.ctypeslib.ndpointer(dtype='float64',flags=['C_CONTIGUOUS','ALIGNED'])
  lib.fixed_loss.argtypes=[I,I,Z,J,J,J,J,J]
  lib.dual.argtypes=[I,I,Z,J,J,J,J]
  self.lib=lib
 def fixed(self,z,y,b=None):
  n,v=z.shape
  if b is None:b=np.zeros(v,dtype='int64')
  assert y.shape==(n,) and b.shape==(v,)
  o=np.empty(2,dtype='int64')
  code=self.lib.fixed_loss(n,v,z,y,b,self.table,self.exp,o)
  assert not code,code
  return tuple(map(int,o))
 def dual(self,z,y,w):
  n,v=z.shape
  assert y.shape==(n,) and w.shape==(n,v) and w.flags.writeable
  o=np.empty(3,dtype='int64')
  code=self.lib.dual(n,v,z,y,w,self.table,o)
  assert not code,code
  assert np.all(w.sum(1)==D)
  assert np.array_equal(w.sum(0),D*np.bincount(y,minlength=v))
  return tuple(map(int,o))
 def bpb(self,units,nbytes,up):
  assert nbytes>0
  return F(int(units),nbytes*(self.low2 if (units>=0)==up else self.high2))
def report(val,up):
 # Outward rounding to 9 decimals for machine-readable display.
 a=val*10**9
 return (-int((-a)//1) if up else int(a//1))/10**9
