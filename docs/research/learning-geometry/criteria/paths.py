"""python3 paths.py paths/decisions.csv affine/decisions.csv paths/means.csv paths/ranks.csv paths.svg"""
from sys import argv
from pathlib import Path
from csv import DictReader
from statistics import mean
from html import escape
def read(n):
 with open(argv[n]) as f:return list(DictReader(f))
def indexed(n,column):return {(x['family'],x[column]):x for x in read(n) if x['strength']=='unit'}
d=indexed(1,'contrast');a=indexed(2,'contrast');v=indexed(3,'arm');r=read(4)
ink='#142e46';gray='#486278';light='#dfebf0';g='#006f64';b='#4059ac';w='#ffffff';bg='#f1f6f9'
svg=['<svg viewBox="0 0 1150 900" width="1150" height="900" xmlns="http://www.w3.org/2000/svg" font-family="Arial, Helvetica, sans-serif"><title>Following one token through a reader</title><desc>The feed-forward path accounts for around three quarters of the observed change on each panel. Its technical interval includes zero. Substituting affine maps loses ground, especially in the first block. The strongest control remains unbeaten.</desc>']
def rec(x,y,u,h,f,r=0):svg.append(f'<rect x="{x}" y="{y}" width="{u}" height="{h}" fill="{f}" rx="{r}"/>')
def txt(x,y,s,size=17,c=ink,bold=0,anchor='start'):
 svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{c}" font-weight="{700 if bold else 400}" text-anchor="{anchor}">{escape(str(s))}</text>')
def line(x,y,u,v,c=light,thick=1):
 svg.append(f'<line x1="{x}" x2="{u}" y1="{y}" y2="{v}" stroke="{c}" stroke-width="{thick}" stroke-linecap="round"/>')
def fmt(x):return ('%+.2f'%x).replace('-','−')
def dot(x,y,c):svg.append(f'<circle cx="{x}" cy="{y}" r="6" stroke="white" stroke-width="1.3" fill="{c}"/>')
rec(0,0,1150,900,w)
txt(36,36,'LEARNING THE GEOMETRY OF RETRIEVAL',15,g,1)
txt(1114,36,'ONE TOKEN   /   SIX STARTS',15,gray,1,'end')
txt(36,84,'Where did the reader learn to correct memory?',35,ink,1)
txt(36,117,'Bits saved per 1,000 bytes at fixed edit strength. Only the extra classifier sees a one-token state.',20,gray)
txt(36,167,'A    Which learned weights mattered?',22,ink,1)
txt(36,199,'Average contribution over all 120 orders of switching five groups from initial to trained weights.',17,gray)
rec(32,422,1086,37,'#e7f5f0',6)
rows=[('Token embedding','E'),('Position','P'),('Normalization','N'),('Attention value and output','V'),('Feed-forward layers','F')]
for i,(label,_) in enumerate(rows):txt(45,285+i*40,label,18,ink,i==4)
families=[('Web',g,335),('Technical',b,745)]
for fam,col,x in families:
 txt(x,233,'Web hosts' if fam=='Web' else 'Technical sites',19,col,1)
 for k in [0,2,4,6]:
  xx=x+28+k*39
  line(xx,262,xx,462,'#8b9eab' if k==0 else light,1.5)
  txt(xx,254,k,14,gray,0,'middle')
 for i,(_,key) in enumerate(rows):
  y=279+40*i;z=d[fam,'share_'+key];mu,lo,hi=[float(z[q])*1000 for q in ('mean','lower','upper')]
  origin=x+28
  line(origin+lo*39,y,origin+hi*39,y,col,3)
  dot(origin+mu*39,y,col)
  txt(x+355,y+6,fmt(mu),17,col,1,'end')
txt(39,489,'Lines show the adjusted bootstrap intervals. Only the Web feed-forward contribution cleared the full rule.',17,gray)
line(36,510,1114,510)
txt(36,549,'B    What if the response were affine?',21,ink,1)
txt(36,580,'Cost of each replacement, in bits per 1,000 bytes',16,gray)
for x,lab,cl in [(400,'Web',g),(515,'Technical',b)]:txt(x,619,lab,16,cl,1,'middle')
for i,(label,key) in enumerate([('Replace both blocks','TT-AA'),('Replace first only','TT-AT'),('Replace second only','TT-TA'),('Shuffle residuals','TT-S')]):
 y=657+i*39
 if i%2==0:rec(36,y-24,529,34,bg,5)
 txt(47,y,label,17,ink,i==0)
 for (fam,col,_),x in zip(families,[400,515]):txt(x,y,fmt(float(a[fam,key]['mean'])*1000),18,col,1,'middle')
line(584,535,584,797)
txt(610,549,'C    How did the state change?',21,ink,1)
txt(610,580,'Saving over adaptive memory and effective dimension',16,gray)
for x,lab,cl in [(662,'Updates',ink),(778,'Web',g),(904,'Technical',b),(1052,'Dimension',ink)]:txt(x,619,lab,16,cl,1,'middle')
for i,(n,key) in enumerate([(0,'00000'),(1,'s1'),(64,'s64'),(216,'11111')]):
 y=657+i*39
 if i%2==0:rec(610,y-24,505,34,bg,5)
 txt(662,y,n,17,ink,i==3,'middle')
 for (fam,col,_),x in zip(families,[778,904]):txt(x,y,fmt(float(v[fam,key]['gain'])*1000),18,col,1,'middle')
 txt(1052,y,'%.1f'%mean(float(z['effective']) for z in r if z['arm']==key),18,ink,1,'middle')
rec(32,814,1086,62,bg,8)
txt(50,841,'Replacing the first block cost more on average. The shuffled control leaves the nonlinear explanation open.',18,ink,1)
txt(50,864,'Previously opened data. Neither family established a gain over the simple blend after calibration.',16,gray)
Path(argv[5]).write_text(''.join(svg)+'</svg>\n')
