import json,numpy as np
data=json.load(open('curves.json'))
colors=['#213d68','#b54223','#007264','#755097']
keys=['raw','fixed','matched','matched_offset']
labels=['Raw','Centered','Matched mean','Offset only¹']
ink='#142840';muted='#4a6075'
def label(x,y,s,size=17,c=ink,b=400,a='start'):
 print(f'<text x="{x}" y="{y}" font-size="{size}" fill="{c}" font-weight="{b}" text-anchor="{a}">{s}</text>')
def path(pts,c,w=2,dash='none'):
 d=' '.join('%.2f,%.2f'%p for p in pts)
 print(f'<polyline fill="none" points="{d}" stroke="{c}" stroke-width="{w}" stroke-dasharray="{dash}"/>')
print('<svg xmlns="http://www.w3.org/2000/svg" width="960" height="650" viewBox="0 0 960 650" font-family="Arial,sans-serif" role="img"><title>Training with identical decoder predictions</title><rect width="960" height="650" fill="#f5f8fb" rx="16"/>')
label(36,43,'What changes when we subtract the average?',30,ink,700)
for j,(name,col) in enumerate(zip(labels,colors)):
 x=42+j*223;path([(x,78),(x+26,78)],col,4);label(x+35,84,name,18,col,600)
def panel(x,y,width,height,title,curves,steps):
 label(x-40,y-28,title,19,ink,700)
 lo=min(0,np.min(curves));hi=max(0,np.max(curves))
 d=(hi-lo)*.08;lo-=d;hi+=d
 def X(i):return x+width*i/(len(steps)-1)
 def Y(v):return y+height*(hi-v)/(hi-lo)
 for v in [lo,0,hi]:
  if v and abs(Y(v)-Y(0))<18:continue
  path([(x,Y(v)),(x+width,Y(v))],muted if v==0 else '#d5dfe7',1)
  label(x-9,Y(v)+5,f'{v:.2f}' if v else '0',15,muted,400,'end')
 for i,t in enumerate(steps):
  if t%128==0:label(X(i),y+height+22,t,16,muted,400,'middle')
 for a,c in zip(curves,colors):
  path([(X(j),Y(v)) for j,v in enumerate(a)],c,2.7)
  if len(a)==4:
   for j,v in enumerate(a):print(f'<circle cx="{X(j)}" cy="{Y(v)}" r="4" fill="{c}"/>')
panel(84,147,815,119,'Average training shift in log odds of a new token',[data[k]['offset'] for k in keys[:2]],range(513))
for i,(p,title) in enumerate([('abstract','128 abstracts'),('books','256 books')]):
 panel(84+465*i,367,350,156,title+' · millinats saved per token',[[a[0] for a in data[k][p]] for k in keys],range(128,513,128))
label(470,573,'Training update',17,ink,600,'middle')
label(38,608,'¹ Matched mean and offset only copy the raw mean at every step. All three share the blue path above.',16)
label(38,633,'Lower panels compare each reader with the same decoder alone at four checkpoints. Higher is better.',16)
print('</svg>')
