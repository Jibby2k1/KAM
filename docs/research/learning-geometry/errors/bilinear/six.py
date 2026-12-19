import common
def six(fn):
 def f(*a):
  v=fn(*a)
  assert v.shape[-2]==8 and (v[...,5:6,:]==v[...,6:,:]).all()
  return v[...,:6,:]
 return f
if __name__=='__main__':
 import runpy
 common.verify('FIX.sha')
 common.forecast=six(common.forecast)
 runpy.run_path('calibrate.py',run_name='__main__')
