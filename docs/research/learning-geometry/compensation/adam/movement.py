"""Render the training geometry from the aggregate table. Plain Python 3."""
import html,csv,sys
from pathlib import Path
base=Path(__file__).resolve().parent
def chart(source,output):
 with source.open() as f:
  rows=[r for r in csv.DictReader(f) if r['region']=='all' and r['kind']=='D']
 assert len(rows)==20 and all(int(r['seeds'])==6 for r in rows)
 tab={(r['stage'],r['arm']):r for r in rows}
 answer=['<svg xmlns="http://www.w3.org/2000/svg" width="1140" height="662" viewBox="0 0 1140 662" role="img"><title>Directional changes after the optimizer</title><desc>Angles to ordinary training for four choices of loss, first before the optimizer and then after its first update. The second chart compares a half-restored gradient with the midpoint of ordinary and mixed training, before and after the optimizer.</desc>']
 ink='#142f47';teal='#006d64';rust='#a33e18';gray='#485f73';pale='#f1f5f8';grid='#cddbe5'
 def text(x,y,t,size=18,col=ink,bold=False,anchor='start'):
  answer.append(f'<text x="{x}" y="{y}" font-size="{size}" font-family="Arial, sans-serif" font-weight="{700 if bold else 400}" text-anchor="{anchor}" fill="{col}">{html.escape(t)}</text>')
 def rect(x,y,w,h,c):
  answer.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')
 def line(x,y,x1,y1,c=grid,w=2):
  answer.append(f'<line x1="{x}" y1="{y}" x2="{x1}" y2="{y1}" stroke="{c}" stroke-width="{w}"/>')
 def dot(x,y,r,c):
  answer.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/>')
 rect(0,0,1140,662,'#ffffff')
 text(28,35,'KAM    /    LEARNING THE GEOMETRY OF RETRIEVAL',15,teal,True)
 text(1112,35,'DOT ATTENTION    /    SIX PAIRED STARTS',15,gray,True,'end')
 text(28,86,'What happens when AdamW takes the first step?',39,ink,True)
 text(30,122,'Equal parts ordinary and mixed loss average the gradients. AdamW rescales each coordinate separately.',20,gray)
 for x,width in ((28,556),(600,512)):rect(x,153,width,382,pale)
 text(49,193,'Direction relative to ordinary training',24,ink,True)
 text(621,193,'Distance from the midpoint',24,ink,True)
 text(49,222,'Angles to the ordinary gradient and its first step',17,gray)
 text(621,222,'Relative to half the separation of the endpoints',17,gray)
 for x,color,tag in [(56,teal,'Gradient'),(213,rust,'First step')]:
  dot(x,255,6,color);text(x+15,261,tag,18,color,True)
 text(557,261,'0° means aligned',16,gray,False,'end')
 for deg in range(0,26,5):
  x=188+deg*13.6
  line(x,288,x,493,grid,1);text(x,517,f'{deg}°',16,gray,False,'middle')
 for i,(arm,label) in enumerate([('M','Mixed loss'),('B','Reassigned'),('U','Uniform'),('H','Half restored')]):
  y=309+i*54
  text(48,y+6,label,17,ink,True)
  def coord(step):
   value=float(tab[step,arm]['angle']);assert 0<=value<=25
   return 188+13.6*value,value
  x,v=coord('gradient');u,w=coord('1')
  line(x,y,u,y,'#aabcc9',3)
  for a,b,c in [(x,v,teal),(u,w,rust)]:
   dot(a,y,6,c);text(a,y-11,f'{b:.1f}°',16,c,True,'middle')
 for j in range(5):
  y=456-j*42
  line(690,y,1084,y,grid,1);text(673,y+5,f'{j*25}%',15,gray,False,'end')
 xvals=[734,833,932,1031]
 tvals=['gradient','1','64','216']
 mvals=[100*float(tab[s,'H']['midpoint_error']) for s in tvals]
 assert mvals[0]<.01 and max(mvals)<100
 for i,(x,m,label) in enumerate(zip(xvals,mvals,['Gradient','Step 1','Step 64','Step 216'])):
  y=456-m*1.68
  col=teal if i==0 else rust
  if i:line(xvals[i-1],456-mvals[i-1]*1.68,x,y,'#98aebe',3)
 for i,(x,m,label) in enumerate(zip(xvals,mvals,['Gradient','Step 1','Step 64','Step 216'])):
  y=456-m*1.68
  col=teal if i==0 else rust
  dot(x,y,7,col)
  text(x+(-17 if i==0 else (18 if i==2 else 0)),y-17,f'{m:.1f}%' if i else '<0.01%',18,col,True,'middle')
  text(x,486,label,16,ink,True,'middle')
 text(887,516,'Steps show displacement from initialization.',16,gray,False,'middle')
 text(29,572,'The endpoints are ordinary and mixed training. Zero distance means the halfway rule averages their vectors exactly.',18,ink)
 text(29,603,'A value near 100% can arise when separate coordinates move toward different endpoints. The chart uses the model’s',18,gray)
 text(29,629,'original parameter coordinates. Values are means over starts. Checkpoints have equal spacing.',18,gray)
 with output.open('x') as f:f.write('\n'.join(answer+['</svg>']))
if __name__=='__main__':chart(base/'trajectories.csv',base/'movement.svg')
