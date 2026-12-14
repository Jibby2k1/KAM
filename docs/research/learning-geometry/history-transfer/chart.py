import csv
def rows(name):return list(csv.DictReader(open(name+'.csv')))
c=rows('contrasts');g=rows('geometry')[4:];e=rows('explore')
p=sum(float(i['parallel']) for i in g)/sum(float(i['energy']) for i in g)
navy='#112942';teal='#007566';orange='#ad461b';gray='#486077'
f=open('movement.svg','w')
def put(s):print(s,file=f)
def label(x,y,s,size=17,col=navy,b=400,align='start'):
 put(f'<text x="{x}" y="{y}" fill="{col}" font-size="{size}" font-weight="{b}" text-anchor="{align}">{s}</text>')
def line(x,y,u,v,col,w):put(f'<path d="M{x} {y} L{u} {v}" stroke="{col}" stroke-width="{w}"/>')
put('<svg xmlns="http://www.w3.org/2000/svg" width="960" height="548" viewBox="0 0 960 548" font-family="Arial,sans-serif" role="img"><title>Conditional score movement and loss saved on 100 Kubernetes articles</title><rect width="960" height="548" rx="16" fill="#f7f9fc"/>')
label(36,47,'Most of the movement went elsewhere',30,navy,700)
label(36,80,'Share of squared movement in raw scores, weighted by baseline token probabilities',18,gray)
x=36+888*p
line(36,112,x,112,teal,24);line(x,112,924,112,orange,24)
label(36,154,f'{p:.1%} scale',18,teal,700);label(924,154,f'{1-p:.1%} other changes',18,orange,700,'end')
label(36,208,'How much did predictions improve?',23,navy,700)
label(36,237,'Millinats saved per token relative to the detached decoder. Farther right is better.',17,gray)
for t in range(0,31,10):
 a=358+15*t;line(a,256,a,469,gray if t==0 else '#dbe3eb',1);label(a,490,str(t),15,gray,400,'middle')
for j,(s,r,color) in enumerate(zip(['Full raw change','Scale alone','Other changes alone','Separate calibration¹','Complete predictor¹'],[c[0],e[0],e[1],c[2],c[3]],[navy,teal,orange,navy,navy])):
 y=279+40*j+(20 if j>=3 else 0)
 if j==3:line(36,y-30,924,y-30,'#cbd6de',1)
 m,l,h=[-float(r[k]) for k in ['mean','upper','lower']]
 label(36,y+6,s,18,color,600)
 line(358+15*l,y,358+15*h,y,color,3)
 put(f'<circle cx="{358+15*m}" cy="{y}" r="6" fill="{color}"/>')
 label(923,y+6,f'{m:.2f}',18,color,700,'end')
label(36,526,'¹ Scales fitted on abstracts. Intervals account for shared articles and starts. The two isolated edits are exploratory.',16,gray)
put('</svg>')
