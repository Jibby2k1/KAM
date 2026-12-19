"""Generate the standalone summary from the aggregate CSVs using standard Python."""
import csv
from html import escape
from pathlib import Path
from xml.etree import ElementTree
def rows(file):
 with open(file+'.csv') as f:return list(csv.DictReader(f))
c={(r['family'],r['contrast']):[1000*float(r[k]) for k in ('saved','low','high')] for r in rows('contrasts')}
m={r['family']:[1000*float(r[k]) for k in ('slope','cost','effect')] for r in rows('mechanism')}
ink='#172d43'; gray='#4c6270'; line='#d7e0e0'; web='#076756'; tech='#3557a8'; amber='#ad5124'
s=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 740" width="1100" height="740" role="img" aria-labelledby="head desc">',
 '<title id="head">Choosing how much to trust three prior examples</title>',
 '<desc id="desc">A prefix-based linear rule saved 9.68 and 8.43 bits per thousand bytes above a calibrated constant on Web and technical text. Pair interactions saved a further 1.05 and 0.31, respectively. They failed to improve consistently over additive curves or shuffled controls. The lower chart divides this last gain into an alignment term and a KL cost.</desc>',
 '<rect width="1100" height="740" fill="#fafbf8"/>',
 '<g font-family="Arial, Helvetica, sans-serif">']
def txt(x,y,t,size=17,color=ink,weight=400,anchor='start'):
 s.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(t))}</text>')
def rect(x,y,w,h,col):
 s.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{col}"/>')
def dot(x,y,col,box=False):
 if box:rect(x-5,y-5,10,10,col)
 else:s.append(f'<circle cx="{x}" cy="{y}" r="5.5" fill="{col}"/>')
txt(42,42,'When should a reader trust three votes?',32,ink,700)
txt(42,73,'Savings per 1,000 bytes of text. Larger values mean better forecasts.',19,gray)
dot(51,106,web)
txt(68,112,'Web · 128 hosts',17,web,600)
dot(260,106,tech,True)
txt(277,112,'Technical · 428 publication days across four sites',17,tech,600)
txt(1055,112,'6 paired starts',16,gray,400,'end')
def panel(top,labels,domain,ticks,header):
 txt(42,top,header,19,ink,700)
 x=lambda a:285+655*(a-domain[0])/(domain[1]-domain[0])
 for tick in ticks:
  rect(x(tick),top+29,1.8 if tick==0 else 1,55*len(labels),gray if tick==0 else line)
  txt(x(tick),top+46+55*len(labels),tick,14,gray,400,'middle')
 for i,(key,label) in enumerate(labels):
  y=top+55+55*i
  txt(42,y+5,label,17)
  for j,(fam,col) in enumerate([('Web',web),('Technical',tech)]):
   est,low,high=c[fam,key]
   assert domain[0]<low<=est<=high<domain[1]
   pos=y+10*(2*j-1)
   rect(x(low),pos-1.45,x(high)-x(low),2.9,col)
   for edge in (low,high):rect(x(edge)-.9,pos-5,1.8,10,col)
   dot(x(est),pos,col,j)
   txt(1055,pos+5,f'{est:+.2f}',16,col,600,'end')
panel(153,[('linear-constant','Linear vs constant')],(-1,15),[0,3,6,9,12,15],'The value of reading the prefix')
panel(296,[('product-linear','Products vs linear'),('product-additive','Products vs additive curves'),('product-shuffle','Products vs shuffled')],(-1,2.5),[-1,-.5,0,.5,1,1.5,2,2.5],'A closer look at pairs of clues   ·   expanded scale')
txt(42,532,'What consumed the local gain from adding products?',19,ink,700)
for i,(fam,col) in enumerate([('Web',web),('Technical',tech)]):
 y=566+37*i
 slope,cost,net=m[fam]
 txt(42,y+5,fam,17,col,600)
 rect(165,y-10,net*167,20,col)
 rect(165+net*167,y-10,cost*167,20,'#dfb29a')
 txt(690,y+5,f'{slope:.2f}  −  {cost:.2f}  =  {net:.2f}',17,ink,600)
 txt(895,y+5,f'{cost/slope:.0%} cost',16,amber,600)
txt(42,644,'Local gain  −  KL cost  =  realized saving. The peach segment shows how much the forecast moved.',16,gray)
txt(42,688,'Whiskers are simultaneous 95% intervals across 20 contrasts, resampling Web hosts or days within each site.',16,gray)
txt(42,713,'Previously studied panels, with equal weight per technical site. The fitted readers and donor bank stay fixed.',16,gray)
s.append('</g></svg>')
doc='\n'.join(s)
ElementTree.fromstring(doc)
Path('summary.svg').write_text(doc)
