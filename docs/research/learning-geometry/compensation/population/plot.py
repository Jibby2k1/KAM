"""Rebuild both figures from the published population tables. Standard Python."""
from pathlib import Path
import csv,html,math
base=Path(__file__).resolve().parent
with (base/'fixed.csv').open() as f:
 rows={(r['law'],int(r['step']),r['arm']):r for r in csv.DictReader(f)}
with (base/'hidden.csv').open() as f:
 bank={(int(round(100*float(r['rho']))),r['arm']):float(r['p']) for r in csv.DictReader(f)
       if float(r['q'])==.8 and int(r['step'])==8192}
with (base/'targets.csv').open() as f:
 vista={(int(round(100*float(r['rho']))),int(r['branch'])):float(r['mixed_target']) for r in csv.DictReader(f)
       if r['family']=='visible' and float(r['q'])==.8}
ink='#102d42';teal='#007064';gray='#465f72';rust='#b4441f';blue='#3457ac';pale='#f0f5f7';grid='#cfdde4';gold='#805319'
def rect(x,y,w,h,c):o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')
def txt(x,y,t,s=18,c=ink,b=0,a='start'):o.append(f'<text x="{x}" y="{y}" font-size="{s}" font-family="Arial, sans-serif" font-weight="{700 if b else 400}" text-anchor="{a}" fill="{c}">{html.escape(t)}</text>')
def line(x,y,u,v,c,w=2):o.append(f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{c}" stroke-width="{w}"/>')
def dot(x,y,r,c):o.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/>')
def start(title,subtitle,description):
 o.clear()
 o.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="665" viewBox="0 0 1160 665" role="img"><title>{html.escape(title)}</title><desc>{html.escape(description)}</desc>')
 rect(0,0,1160,665,'white')
 txt(26,32,'KAM    /    LEARNING THE GEOMETRY OF RETRIEVAL',15,teal,1)
 txt(1134,32,'EXACT POPULATION    /    17 STARTS',15,gray,1,'end')
 txt(25,84,title,37,ink,1)
 txt(27,122,subtitle,20,gray)
 rect(24,183,548,376,pale);rect(588,183,548,376,pale)
def end(name,l1,l2):
 txt(26,601,l1,20,ink,1)
 txt(26,638,l2,17,gray)
 (base/(name+'.svg')).write_text('\n'.join(o+['</svg>'])+'\n')
o=[]
start('When memory changes what the reader learns','A is right 55% of the time. During training, memory supplies 15% of the final prediction on each mixed example.','When memory always picks A, ordinary training and a slower control approach 55%. Mixed training approaches 47.06%. The effect reverses if memory always picks B.')
legend=[('ordinary','Ordinary loss',teal),('rate','Same weight per label',blue),('partial','Half of each loss',gold),('mixed','Mixed loss',rust)]
for (arm,label,c),x in zip(legend,[32,286,625,946]):
 line(x,155,x+29,155,c,4);dot(x+14,155,5,c)
 txt(x+40,161,label,18,c,1)
txt(47,222,'Memory always picks A',23,ink,1)
txt(47,252,'Mean probability of A without memory',18,gray)
x=lambda t:93+389*math.log1p(t)/math.log(217)
y=lambda p:503-1830*(p-.44)
for p in [.45,.50,.55]:
 line(94,y(p),482,y(p),gray if p==.50 else grid,1.5)
 txt(82,y(p)+6,f'{p:.0%}',16,gray,0,'end')
for t in [0,1,4,16,64,216]:
 txt(x(t),520,str(t),16,gray,0,'middle')
txt(297,546,'Gradient steps   /   log scale for step + 1',16,gray,0,'middle')
for arm,_,c in legend:
 last=None
 for t in [0,1,2,4,8,16,32,64,128,216]:
  p=float(rows['unanimous_A',t,arm]['p'])
  coord=(x(t),y(p))
  if last:line(*last,*coord,c,2 if arm=='rate' else 4)
  dot(*coord,3 if arm=='rate' else 4,c)
  last=coord
 if arm!='rate':txt(493,last[1]+5,f'{p:.1%}',17,c,1)
txt(611,222,'Reverse the memory vote',23,ink,1)
txt(611,252,'Mixed training after 216 steps, memory removed',18,gray)
x=lambda p:748+1860*(p-.55)+150
for value in [.50,.55,.60,.65]:
 line(x(value),288,x(value),492,gray if value==.55 else grid,1.5)
 txt(x(value),520,f'{value:.0%}',16,gray,0,'middle')
for j,(key,label) in enumerate([('unanimous_A','All A'),('calibrated','55% A'),('unanimous_B','All B')]):
 p=float(rows[key,216,'mixed']['p'])
 yy=324+69*j
 txt(611,yy+6,label,18,ink,1)
 line(x(.55),yy,x(p),yy,rust,4)
 dot(x(p),yy,7,rust)
 txt(x(p)+(-13 if j==2 else 13),yy-15,f'{p:.2%}',17,rust,1,'end' if j==2 else 'start')
txt(883,546,'Reader probability of A',16,gray,0,'middle')
end('training','Reducing the average update weight slows learning. Which label loses weight changes the destination.','The control uses the same mean weight as mixed training on both labels at every step. Each reader has a single trainable number.')

start('Same word frequencies, different corrections','A appears 80% of the time. Memory votes A 80% of the time. Only the link between the two changes.','When memory is less informative than its assigned share, the hidden reader shifts below 80%. A reader that sees the vote can reverse its direction to compensate, while preserving an 80% average.')
txt(28,160,'Reliability measures how much the probability of A rises when the vote switches from B to A.',18,gray)
txt(48,222,'Reader cannot see the vote',22,ink,1)
txt(48,253,'Standalone prediction after 8,192 updates',18,gray)
txt(611,222,'Reader can see the vote',22,ink,1)
txt(611,253,'Optimal standalone prediction for each vote',18,gray)
for j in [0,1]:
 x=lambda t:154+564*j+151*t/15
 y=(lambda p:392-7500*(p-.8)) if j==0 else (lambda p:391-540*(p-.8))
 for p in ([.79,.8,.81] if not j else [.65,.8,.95]):
  line(x(0)-25,y(p),x(30)+26,y(p),gray if p==.8 else grid,1.5)
  txt(x(0)-36,y(p)+6,f'{p:.0%}',16,gray,0,'end')
 for t in [0,15,30]:
  txt(x(t),521,f'{t:.0f} pts',17,gray,0,'middle')
 txt(x(15),545,'Reliability',16,gray,0,'middle')
 for t in [0,15,30]:
  if not j:
   p=bank[t,'mixed']
   line(x(t),y(.8),x(t),y(p),blue,4)
   dot(x(t),y(p),7,blue)
   txt(x(t),y(p)+(26 if t==0 else -17),f'{p:.2%}',17,blue,1,'middle')
  else:
   for v,c,label in [(0,rust,'B'),(1,teal,'A')]:
    p=vista[t,v]
    if t!=15:
     line(x(t),y(.8),x(t),y(p),c,4)
     dot(x(t),y(p),7,c)
     txt(x(t),y(p)+(-15 if p>.8 else 27),f'{label}   {p:.1%}',17,c,1,'middle')
    elif v==1:
     dot(x(t),y(.8),7,ink)
     txt(x(t),y(.8)-16,'Both   80%',17,ink,1,'middle')
end('reliability','With an uninformative vote, the second reader learns to favor A more when memory says B.','Each system mixes memory at 15%. The right panel gives the base reader a separate parameter per vote. The two vertical scales differ.')
