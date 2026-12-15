import csv,math
def read(name):
 with open(name+'.csv') as f:return list(csv.DictReader(f))
m=read('geometry');g=read('gates');k=read('kl')
assert (len(m),len(g),len(k))==(576,48,96)
def lookup(panel,axis,arm,step,metric,rm):
 r,=[t for t in m if list(t.values())[:6]==[panel,axis,arm,str(step),metric,rm]]
 return [float(v) for v in list(r.values())[6:]]
for r in m:
 x,y,c,s,a=map(float,list(r.values())[6:])
 assert x>=0 and y>=0 and abs(s)<=1+1e-10
 assert abs(c-s*math.sqrt(x*y))<1e-13
 assert abs(a+2*c/(x+y))<1e-10
for r in g:
 p,d,h,t=list(r.values())[:4]
 a,l,u,n,s,b=map(float,list(r.values())[4:])
 assert abs(lookup(p,d,h,512,'cross',t)[4]-a)<1e-10
 assert abs(lookup(p,d,h,512,'wrong',t)[4]-b)<1e-10
 assert s==int(l>0 and n>=7)-int(u<0 and n<=1)
for r in k:
 p,d,h,t,v=list(r.values())[:5]
 x,y,c,_,_=lookup(p,d,h,t,'local','none')
 a,b,e=map(float,list(r.values())[5:])
 assert abs(2*b-{'rest':x,'branch':y,'net':x+y+2*c}[v])<1e-12
 assert abs(e-(b/a-1))<1e-10
for arm in 'GU':
 print(arm,'rows in percent, two orientations each')
 for p in ['wire','bill','abstract','kube']:
  for a in 'OP':
   v=[lookup(p,a,arm,512,metric,t)[-1] for metric,t in [('cross','none'),('cross','scale'),('cross','both'),('wrong','both'),('same','both'),('pair','both'),('uniform','both')]]
   print(p,a,*[round(100*x,2) for x in v])
 for t in ['none','scale','both']:
  q=[r for r in g if r['arm']==arm and r['removal']==t]
  print(t, 'pass',sum(int(r['sign'])==1 for r in q),'beat shift',sum(float(r['cancellation'])>float(r['wrong_passage']) for r in q))
print('max absolute relative KL error',max(abs(float(r['relative_error'])) for r in k))
