"""Run python3 plot.py parts/means.csv parts/ranks.csv swap.svg"""
from pathlib import Path
from sys import argv
from csv import DictReader
from statistics import mean
from html import escape
read=lambda f:list(DictReader(open(f)))
sr=read(argv[1]);rr=read(argv[2])
c='#142e46';h='#425d70';g='#007367';a='#bd4b17';gray='#e7eef3'
out=['<svg viewBox="0 0 1100 732" width="1100" height="732" xmlns="http://www.w3.org/2000/svg" font-family="Arial, Helvetica, sans-serif"><title>Swap the two parts of a state predictor</title><desc>Two by two comparisons for two-token state corrections. Rows indicate embedding training. Columns indicate training of the rest of the state provider. The largest differences track the column on Web text. The difference is unresolved on technical sites.</desc>']
def rect(x,y,w,b,color,r=0):out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{b}" rx="{r}" fill="{color}"/>')
def txt(x,y,s,size=17,color=c,bold=0,anchor='start'):
 out.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{700 if bold else 400}" text-anchor="{anchor}">{escape(s)}</text>')
rect(0,0,1100,732,'white')
txt(32,34,'LEARNING THE GEOMETRY OF RETRIEVAL',15,g,1)
txt(1066,34,'LAST TOKEN WITHHELD FROM PROBE FIT',15,h,1,'end')
txt(32,83,'Where does the useful signal come from?',36,c,1)
txt(32,118,'Hold the forecast fixed. Swap the embeddings or the layers that process the last two tokens.',21,h)
rect(32,143,1036,52,'#ecf4f7',5)
txt(49,176,'Bits saved per 1,000 bytes over the adaptive mixture',20,c,1)
txt(712,176,'+  Improvement',18,g,1)
txt(904,176,'−  Higher loss',18,a,1)
def get(fam,k,s):
 rows=[float(r['gain'])*1000 for r in sr if r['arm']==k and r['family']==fam and r['strength']==s]
 assert len(rows)==1
 return rows[0]
def fmt(v):return ('+' if v>0 else '−')+f'{abs(v):.2f}'
for j,fam in enumerate(('Web','Technical')):
 x=32+530*j
 txt(x,234,'A   Web hosts' if not j else 'B   Technical sites',23,c,1)
 txt(x+314,266,'Layers after the embedding',17,h,1,'middle')
 for i in range(2):txt(x+216+i*193,294,['Initial','Trained'][i],17,h,0,'middle')
 txt(x,294,'Embedding',16,h,1)
 for i in range(2):
  y=308+i*109
  txt(x,y+52,['Initial','Trained'][i],19,c,1)
  for l in range(2):
   u=x+122+l*193;key=str(i)+str(l);v=get(fam,key,'nested');t=get(fam,key,'unit')
   color=g if v>0 else a
   rect(u,y,185,101,'#d1eee9' if v>=.5 else '#f0f3f6',5)
   txt(u+92.5,y+47,fmt(v),32,color,1,'middle')
   txt(u+92.5,y+79,'Fixed step   '+fmt(t),15,h,0,'middle')
rect(32,542,1036,98,'#edf3f6',5)
txt(50,572,'Effective dimensions of the 48 features',20,c,1)
txt(50,609,'Mean across starts and fitting folds',17,h)
for i,k in enumerate(['00','10','01','11']):
 vals=[float(r['effective']) for r in rr if r['arm']==k]
 assert len(vals)==24
 x=482+i*151
 txt(x,575,['Both initial','Embed only','Layers only','Both trained'][i],16,h,1,'middle')
 rect(x-62,595,124,9,'#cedae0')
 rect(x-62,595,124*mean(vals)/48,9,g)
 txt(x,628,f'{mean(vals):.1f}',17,c,1,'middle')
txt(32,675,'Large numbers use a strength chosen on separate development hosts and token groups. Six starts per cell.',18,h)
txt(32,706,'The trained layers helped on Web. Neither panel established a gain over the earlier blend of forecasts.',18,c,1)
out.append('</svg>')
Path(argv[3]).write_text('\n'.join(out)+'\n')
