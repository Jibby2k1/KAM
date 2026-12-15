import numpy as np,csv
from PIL import Image,ImageDraw,ImageFont
im=Image.new('RGB',(1640,1120),'#f7fafc');p=ImageDraw.Draw(im)
ink='#142c41';gray='#435c73';blue='#1163a0';rust='#ad4119';teal='#006c62'
def txt(x,y,s,n=28,c=ink,b=False,anchor='lm'):
 f=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial'+(' Bold' if b else '')+'.ttf',n)
 l,t,r,b=p.textbbox((x,y),s,font=f,anchor=anchor)
 assert l>=0 and r<1640 and b<1120
 p.text((x,y),s,font=f,fill=c,anchor=anchor)
txt(55,67,'Two directions can cover more of the problem',50,b=True)
txt(55,138,'Each line connects a pair of starts with identical readout weights. Each dot averages 12 training samples.',28,gray)
data=np.load('raw.npz')
for col in range(2):
 x=208+col*780
 txt(x+260,245,['Adam','Adam with a shared scale per vector'][col],33,ink,True,'mm')
 Y=lambda val:790-455*(val-.75)/.25
 for v in range(75,101,5):
  y=Y(v/100)
  p.line((x-42,y,x+554,y),fill='#cedbe6',width=2)
  txt(x-58,y,str(v)+'%',23,gray,False,'rm')
 arr=np.array([data[k+str(col)][:,:,0].mean(0) for k in ['I','O']])
 print(arr.min(),arr.max(),sum(arr[1]>arr[0]))
 assert arr.min()>=.75
 for j,(a,b) in enumerate(arr.T):
  t=(j-15.5)*3.7
  c='#84b9c4' if b>=a else '#da8c72'
  p.line((x+t,Y(a),x+500+t,Y(b)),fill=c,width=3)
 for i,values in enumerate(arr):
  X=x+500*i
  for j,v in enumerate(values):
   z=X+(j-15.5)*3.7;y=Y(v);p.ellipse((z-3,y-4,z+3,y+4),fill=blue if not i else teal)
  y=Y(values.mean());p.polygon([(X-13,y),(X,y-13),(X+13,y),(X,y+13)],fill=ink)
  txt(X,852,['Independent','Perpendicular'][i],28,ink,True,'mm')
  txt(X,905,f'{values.mean()*100:.2f}% mean',27,blue if not i else teal,True,'mm')
txt(820,993,'A set counts only if all four sign choices are right. The same 8,281 magnitude pairs are tested throughout.',27,gray,False,'mm')
txt(820,1054,'Diamonds mark means. Red lines indicate starts where perpendicular directions reduced accuracy.',27,gray,False,'mm')
im.save('frames.png');im.resize((820,560),Image.Resampling.LANCZOS).save('preview.png')
