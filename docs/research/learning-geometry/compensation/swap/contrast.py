"""Plot the two matched prefix edits. Data are aggregate already."""
from pathlib import Path
import csv,html
base=Path(__file__).resolve().parent
with (base/'means.csv').open() as f:
 data={r['family']:[float(r[n])*1000 for n in ('key','sham','difference')] for r in csv.DictReader(f) if r['model']=='D' and r['field']=='M_suppression'}
o=['<svg xmlns="http://www.w3.org/2000/svg" width="1140" height="598" viewBox="0 0 1140 598" role="img"><title>Move the same edit one token earlier</title><desc>In both Web and technical writing, shifting a token edit one position back reproduces most of the response change.</desc>']
ink='#122d43';teal='#007164';gray='#4b6376';rust='#ae461c';blue='#3159a1';pale='#f1f5f8'; grid='#d3dfe6'
def rect(x,y,w,h,c):o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')
def text(x,y,t,s=18,c=ink,b=0,a='start'):o.append(f'<text x="{x}" y="{y}" font-size="{s}" font-family="Arial, sans-serif" font-weight="{700 if b else 400}" text-anchor="{a}" fill="{c}">{html.escape(t)}</text>')
def line(x,y,u,v,c,w=2):o.append(f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{c}" stroke-width="{w}"/>')
def dot(x,y,r,c):o.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/>')
rect(0,0,1140,598,'#ffffff')
text(28,35,'KAM    /    LEARNING THE GEOMETRY OF RETRIEVAL',15,teal,1)
text(1110,35,'FROZEN DOT READERS   /   NO LOOKUP AT TEST',15,gray,1,'end')
text(28,90,'Does the change follow the exact address?',39,ink,1)
text(29,127,'Replace b with d. Keep the same earlier prefix, final token and two sets of suggestions for scoring.',20,gray)
for j,(tag,a,b,c) in enumerate([('Change the address','sbc','sdc',teal),('Keep the address fixed','bsc','dsc',rust)]):
 x=27+j*553
 rect(x,157,529,158,pale)
 text(x+22,190,tag,21,c,1)
 for i,seq in enumerate([a,b]):
  l=x+22+i*284
  for h,letter in enumerate(seq):
   chosen=letter in 'bd'
   rect(l+64*h,205,56,53,c if chosen else '#ffffff')
   text(l+64*h+28,241,letter,28,'white' if chosen else ink,1,'middle')
  line(l+64,267,l+184,267,ink,2)
  text(l+124,294,'last two',16,gray,0,'middle')
 text(x+231,240,'to',20,gray,1)
text(30,357,'Drop in alignment with the suggestions after training with memory',24,ink,1)
text(1110,357,'Millinats per contrast',17,gray,0,'end')
for j,(fam,lab) in enumerate([('Web','Web'),('Technical','Technical')]):
 x=30+j*555
 text(x,401,lab,20,ink,1)
 a,b,net=data[fam]
 for i,(value,c,name) in enumerate([(a,teal,'Key'),(b,rust,'Earlier')]):
  y=429+35*i
  text(x,y+6,name,17,c,1)
  rect(x+74,y-10,value*136,20,c)
  text(x+88+value*136,y+6,f'{value:.3f}',18,c,1)
 text(x,510,f'Difference   {net:+.3f} millinats',18,ink,1)
line(30,535,1110,535,grid,1)
text(30,570,'The differences are small relative to uncertainty on both panels. The edits can change how natural a prefix sounds.',18,gray)
(base/'contrast.svg').write_text('\n'.join(o+['</svg>']))
