"""Rebuild from the aggregate comparison table with Python's standard library."""
import csv
from html import escape
from pathlib import Path
with open('decisions.csv') as stream:
 d={(r['family'],r['kind'],r['contrast']):r for r in csv.DictReader(stream)}
ink='#142f46';light='#435f75';teal='#01776e';blue='#3458b3';gray='#d8e1e9'
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1152" height="670" viewBox="0 0 1152 670" role="img"><title>Do similar hidden states make similar errors?</title><desc>The trained state aligns with errors on average inside the same token pair. Every adjusted interval includes zero, both before and after calibration.</desc>']
def box(x,y,w,h,fill,r=0):svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}"/>')
def text(x,y,msg,size=18,bold=0,color=ink,anchor='start'):
 svg.append(f'<text x="{x}" y="{y}" font-family="Helvetica, Arial, sans-serif" font-size="{size}" font-weight="{700 if bold else 400}" fill="{color}" text-anchor="{anchor}">{escape(msg)}</text>')
def line(x,y,u,v,color,width=1):
 svg.append(f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{color}" stroke-width="{width}" stroke-linecap="round"/>')
def fmt(x,n):return ('{:+.'+str(n)+'f}').format(x).replace('-','−')
box(0,0,1152,670,'#ffffff')
text(35,36,'LEARNING THE GEOMETRY OF RETRIEVAL',16,1,teal)
text(1114,36,'SIX STARTS   /   TWO TEXT FAMILIES',15,1,light,'end')
text(35,88,'Do similar hidden states make similar errors?',39,1)
text(35,128,'Take earlier examples with similar forecast probabilities. Compare the nearest half to all eligible examples.',21,0,light)
box(35,156,1082,375,'#f2f6fa',18)
text(55,200,'Matched tokens',19,1)
text(55,231,'Web or technical text',16,0,light)
for col,(title,sub,ref,scale,color,n) in enumerate([('Direction before calibration','First-order saving at unit scale','direction.F-zero',4,teal,3),('Realized gain after calibration','Exact saving over the calibrated forecast','net.F-A',.05,blue,4)]):
 left=280+col*427;cx=left+141
 text(left,200,title,20,1)
 text(left,231,sub,16,0,light)
 for k in [-1,0,1]:
  x=cx+k*141;line(x,260,x,468,light if not k else gray,1.6 if not k else 1)
  text(x,497,('0' if not k else fmt(k*scale,2 if col else 0)),16,0,light,'middle')
 for j,(kind,fam,label) in enumerate([('Within','Web','Pair  ·  Web'),('Within','Technical','Pair  ·  Technical'),('Across','Web','Last only  ·  Web'),('Across','Technical','Last only  ·  Technical')]):
  y=282+54*j
  if col==0:text(55,y+6,label,17,1 if j%2==0 else 0)
  row=d[fam,kind,ref];mu,a,b=(float(row[k])*1000 for k in ('mean','low','high'))
  assert -scale<a<mu<b<scale and a<0<b
  lo,m,hi=[cx+z/scale*141 for z in (a,mu,b)]
  line(lo,y,hi,y,color,3)
  for x in [lo,hi]:line(x,y-6,x,y+6,color,2)
  svg.append(f'<circle cx="{m}" cy="{y}" r="7" fill="{color}" stroke="white" stroke-width="2"/>')
  text(left+385,y+6,fmt(mu,n),18,1,color,'end')
text(36,567,'Bits saved per 1,000 bytes. Each panel has its own scale. Bars show adjusted 95% intervals.',18,0,light)
text(36,607,'The direction was positive in every start for the same pair. Both intervals still included zero.',22,1)
text(36,641,'“Last only” requires a different previous token. Five of six fits chose zero strength in each design.',18,0,light)
svg.append('</svg>')
Path('errors.svg').write_text('\n'.join(svg))
