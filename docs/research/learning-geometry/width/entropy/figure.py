from pathlib import Path
import csv,html,math
from xml.etree import ElementTree as ET
folder=Path(__file__).resolve().parent
with (folder/'checks.csv').open() as stream:
 results=list(csv.DictReader(stream))
ink='#102e42';green='#006e63';blue='#345cac';grey='#465f72';thin='#d5e0e8';orange='#ae4c17'
S=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 906" width="1080" height="906" role="img"><title>Kernel width reverses which memory rule scores better. The even pairing saves more on the actual predictions.</title>']
def text(x,y,z,sz=19,c=ink,b=400,anchor='start'):
 S.append(f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{sz}" font-weight="{b}" fill="{c}" text-anchor="{anchor}">{html.escape(z)}</text>')
def rect(x,y,w,h,c,r=0):
 S.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{c}"/>')
def line(x,y,x2,y2,c,w=1):
 S.append(f'<path d="M{x} {y} L{x2} {y2}" stroke="{c}" stroke-width="{w}" stroke-linecap="round"/>')
def dot(x,y,r,c):
 S.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/>')
rect(0,0,1080,906,'#f3f7f9',15)
text(38,45,'KAM    /    INFORMATION THEORY                                          FOUR SYNTHETIC FORECASTS',17,green,700)
text(37,104,'Which errors belong together?',44,ink,700)
text(38,144,'Changing the width of the error kernel reverses the ranking of two fixed memory rules.',23,grey)
for left,title,info,c,pairs in [(38,'Even gaps','Two moderate gaps',green,[('10%','40%'),('40%','70%')]),(550,'Split gaps','One exact match, one large gap',orange,[('10%','70%'),('40%','40%')])]:
 rect(left,173,490,134,'white',13)
 text(left+19,211,title,24,c,700)
 text(left+19,242,info,18,ink)
 for j,(u,v) in enumerate(pairs):
  a=left+22+j*232
  text(a,283,u,21,c,700);line(a+58,276,a+135,276,c,3)
  dot(a+60,276,5,c);dot(a+134,276,5,c)
  text(a+150,283,v,21,c,700)
text(39,341,'Percentages show how much probability each forecast left off the correct answer.',19,grey)
rect(38,364,1002,374,'white',13)
text(61,404,'Conditional matrix entropy',24,ink,700)
text(402,404,'Lower scores win',19,grey)
def X(s):return 129+420*s
def Y(h):return 672-h*1120
for i in range(5):
 val=i*.05
 line(129,Y(val),969,Y(val),thin,2)
 text(112,Y(val)+6,format(val,'.2f'),18,grey,400,'end')
text(70,431,'nats',15,grey)
def curve(s,isEven):
 k=math.exp(-s)
 return -math.log((4+(k if isEven else (1+k**4)/2))/5)
for s,name in [(math.log(8/7),'Broad'),(math.log(4),'Narrow')]:
 line(X(s),Y(.2),X(s),Y(0),grey,1)
 text(X(s),708,name,20,ink,700,'middle')
text(421,708,'Increasing precision →',17,grey,400,'middle')
for flag,c in [(False,orange),(True,green)]:
 for i in range(180):
  a=i/90;b=(i+1)/90
  line(X(a),Y(curve(a,flag)),X(b),Y(curve(b,flag)),c,4)
 for s in [math.log(8/7),math.log(4)]:
  dot(X(s),Y(curve(s,flag)),9,'white')
  dot(X(s),Y(curve(s,flag)),6,c)
text(967,445,'Even',18,green,700,'end')
text(965,532,'Split',18,orange,700,'end')
text(39,789,'Actual prediction gain per example',25,ink,700)
for i,(row,c) in enumerate(zip(results,[green,orange])):
 text(40+490*i,834,row['rule']+'    +'+format(float(row['log_gain_nats']),'.3f')+' nats',26,c,700)
text(39,876,'The predictions stay fixed as the diagnostic changes. Each rule uses the other member of the pair.',19,grey)
S.append('</svg>')
src='\n'.join(S)
ET.fromstring(src)
(folder/'width.svg').write_text(src)
