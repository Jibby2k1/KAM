from pathlib import Path
import csv,html,math
from xml.etree import ElementTree as ET
ink='#102e42';green='#006e63';blue='#345cac';grey='#465f72';thin='#d5e0e8';orange='#ae4c17'
S=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 906" width="1080" height="906" role="img"><title>Including the matching group improves alignment with familiar references. Query alignment and log savings remain unresolved.</title>']
def text(x,y,z,sz=19,c=ink,b=400,anchor='start'):
 S.append(f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{sz}" font-weight="{b}" fill="{c}" text-anchor="{anchor}">{html.escape(z)}</text>')
def rect(x,y,w,h,c,r=0):
 S.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{c}"/>')
def line(x,y,x2,y2,c,w=1):
 S.append(f'<path d="M{x} {y} L{x2} {y2}" stroke="{c}" stroke-width="{w}" stroke-linecap="round"/>')
def dot(x,y,r,c):
 S.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/>')
records=list(csv.DictReader(open('inclusion.csv')))
def get(site,name):
 return next(r for r in records if r['family']==site and r['arm']=='narrow' and r['measure']==name)
rect(0,0,1080,906,'#f0f5f8',13)
text(34,43,'KAM     /     MATCHING ERRORS                                       NARROW ENTROPY OBJECTIVE',17,green,700)
text(34,99,'Who benefits from a familiar memory?',42,ink,700)
text(35,145,'We trained the projection with a group of examples or left that group out.',23,grey)
text(35,177,'At prediction time both models had the same examples to choose from.',23,grey)
rect(31,212,1018,536,'white',18)
text(56,252,'Effect of including the group during training',25,ink,700)
def X(z):return 400+z*36
for v in [-2,0,2,4,6,8,10,12,14]:
 line(X(v),310,X(v),685,thin if v else grey,1 if v else 2)
 text(X(v),297,str(v).replace('-','−'),17,grey,400,'middle')
for i,(key,title) in enumerate([('reference','Familiar reference'),('query','New query'),('gain','Actual log saving')]):
 y0=350+125*i
 if i:line(57,y0-47,1026,y0-47,thin)
 text(55,y0+23,title,21,ink,700)
 for j,(site,c) in enumerate([('Web',green),('Technical',blue)]):
  y=y0+j*36
  row=get(site,key)
  def r(k):return 1000*float(row[k])
  text(300,y+6,'Web' if not j else 'Four sites',17,c,700,'end')
  line(X(r('lo_cell')),y,X(r('hi_cell')),y,c,2)
  line(X(r('lo_group')),y,X(r('hi_group')),y,c,8)
  dot(X(r('mean')),y,9,c)
  dot(X(r('mean')),y,4,'white')
  text(1014,y+6,('%+.2f'%r('mean')).replace('-','−'),20,c,700,'end')
line(58,716,117,716,grey,8);text(135,722,'Resample hosts or publication days',18,grey)
line(575,716,634,716,grey,2);text(651,722,'Resample the matched groups',18,grey)
text(35,791,'The reference aligned better. Changes to new predictions remain uncertain.',24,ink,700)
text(35,831,'Alignment differences are in thousandths. Log savings are in millinats per eligible prediction.',19,grey)
text(35,865,'Six starts. 398 Web and 433 technical positions. Both intervals adjust for 16 comparisons.',19,grey)
S.append('</svg>')
src='\n'.join(S)
ET.fromstring(src)
Path('inclusion.svg').write_text(src)
