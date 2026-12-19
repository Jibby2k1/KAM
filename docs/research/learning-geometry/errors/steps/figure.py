"""Recreate the figure from three adjacent aggregate tables with the standard library."""
from pathlib import Path
from html import escape
import csv
root=Path(__file__).resolve().parent
def read(name):
 with (root/(name+'.csv')).open() as f:return list(csv.DictReader(f))
data={(r['arm'],int(r['step'])):r for r in read('curve')}
effects={r['contrast']:r for r in read('contrasts') if r['step']=='32'}
second={r['arm']:r for r in read('second')}
ink='#153246';muted='#486075';paper='#ffffff';ice='#edf4f7';grid='#d1dfe5'
teal='#006c62';purple='#5844ab';rust='#ac451d';slate='#435b77'
W,H=1150,1328
out=[f'<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="title desc" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
'<title id="title">What if the first update is identical?</title>',
'<desc id="desc">Giving ReLU the exact first spline function leaves 97 percent of the address gap. Sustaining a different learning rate helps more. After exact matching and a common optimizer reset the next bend changes differ in both size and direction.</desc>']
def rect(x,y,w,h,c):
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')
def txt(x,y,s,size=21,c=ink,b=False,a='start'):
    out.append(f'<text x="{x}" y="{y}" font-family="Arial, Liberation Sans, sans-serif" font-size="{size}" font-weight="{700 if b else 400}" text-anchor="{a}" fill="{c}">{escape(s)}</text>')
def line(x,y,u,v,c,w=2):
    out.append(f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{c}" stroke-width="{w}"/>')
def dot(x,y,c,size=5):
    out.append(f'<circle cx="{x}" cy="{y}" r="{size}" fill="{c}"/>')
rect(0,0,W,H,paper)
txt(42,44,'LEARNING THE GEOMETRY OF RETRIEVAL   /   CONTROLLED OPTIMIZER EXPERIMENT',16,teal,True)
txt(40,99,'What if the first update is identical?',46,ink,True)
txt(42,144,'The spline and ReLU can express the same rule. Matching all scores after their first update',22)
txt(42,178,'leaves 97% of the spline’s early lead. Keeping the higher learning rate for ReLU helps more.',22)
rect(26,213,1098,427,ice)
txt(50,255,'Spline lead in correct addresses at update 32',28,ink,True)
txt(51,290,'Percentage points, averaged over 24 independent panels. Intervals adjust for 36 comparisons.',20,muted)
def sx(v):return 401+557*v
for i in (0,20,40,60):
 x=sx(i/100)
 line(x,340,x,606,grid)
 txt(x,331,str(i),17,muted,False,'middle')
for i,(k,label,c) in enumerate([
 ('S-R','Standard training',ink),('S-Rn','Match first bend size',slate),('S-Rg','Match first score change size',slate),
 ('S-Re','Match first function exactly',purple),('Sx-Rx','Also reset Adam on both',purple),('S-Rp','Keep the adjusted bend rate',rust)]):
 y=361+46*i
 a,l,h=[float(effects[k][f]) for f in ('estimate','lower','upper')]
 txt(51,y+6,label,20,c,True)
 line(sx(l),y,sx(h),y,c,5)
 dot(sx(a),y,c,8)
 for n in [l,h]:line(sx(n),y-8,sx(n),y+8,c,2)
 txt(1093,y+6,f'{a*100:.1f}   [{l*100:.1f}, {h*100:.1f}]',20,c,True,'end')
txt(42,698,'The very next update separates the readers again',30,ink,True)
txt(43,741,'After matching the full function and resetting Adam, compare each change to the spline’s change.',21)
txt(43,776,'A size ratio of 1 means equal lengths. A cosine of 1 means the same direction.',21)
txt(45,823,'Bend coefficients',20,ink,True)
for x,s in [(356,'Size ratio'),(739,'Direction cosine')]:
 txt(x,823,s,20,ink,True)
for i,(k,label,c) in enumerate([('Sx','Spline',teal),('Hx','Half bend only',slate),('Mx','Full + linear',rust),('Rx','ReLU',purple)]):
 y=863+42*i
 txt(46,y+5,label,20,c,True)
 for x,f in [(356,'bend_ratio'),(739,'bend_cosine')]:
  val=float(second[k][f])
  rect(x,y-12,237,15,ice)
  rect(x,y-12,237*val,15,c)
  txt(x+315,y+4,f'{val:.3f}',19,c,True,'end')
rect(27,1038,1096,180,ice)
txt(49,1076,'The early difference fades with training',24,ink,True)
for x,t in [(455,32),(672,64),(878,128)]:
 txt(x+70,1104,f'Update {t}',18,muted,True,'middle')
for i,(a,label,c) in enumerate([('S','Spline',teal),('R','ReLU',purple),('Rp','ReLU with sustained rate',rust)]):
 y=1135+32*i
 txt(49,y,label,19,c,True)
 for x,t in [(455,32),(672,64),(878,128)]:
  txt(x+70,y,f"{float(data[a,t]['key']):.2%}",19,c,True,'middle')
rect(0,1244,W,84,ink)
txt(43,1280,'Six paired starts per panel   /   256 binary patterns   /   Same 88 slots and training examples',19,paper,True)
txt(43,1310,'Synthetic two-request task. Shortcut agreement falls from 87.5% in training to 12.5% in evaluation.',18,'#d5e6ed')
(root/'steps.svg').write_text('\n'.join(out+['</svg>'])+'\n')
