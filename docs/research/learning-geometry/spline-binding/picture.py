from test import *
from PIL import Image,ImageDraw,ImageFont
ink='#122d42';muted='#425a71'
im=Image.new('RGB',(1720,1460),'#f7f9fb')
p=ImageDraw.Draw(im)
def txt(x,y,s,n=27,c=ink,b=False,anchor='lm'):
 f=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial'+(' Bold' if b else '')+'.ttf',n)
 assert p.textbbox((x,y),s,font=f,anchor=anchor)[2]<1719,s
 p.text((x,y),s,font=f,anchor=anchor,fill=c)
txt(54,66,'Which rule did the model actually learn?',52,b=True)
txt(54,136,'Teal and orange show the two predicted addresses. Small circles mark training inputs and their correct address.',28,muted)
txt(54,186,'Each square spans −1 to 1 on both axes. Horizontal is x, vertical is y. Pale regions indicate uncertainty.',27,muted)
a=np.load('weights.npz');b=np.load('balanced.npz')
rows=list(csv.DictReader(open('summary.csv')))+list(csv.DictReader(open('balanced.csv')))
s=285
x,y=t.meshgrid(t.linspace(-1,1,s),t.linspace(1,-1,s),indexing='xy')
z=t.stack([x,y,t.ones_like(x)],-1).reshape(-1,3)
colors=np.array([[202,83,36],[4,116,112]])
for i,(task,desc,note) in enumerate([('outer','Shortcut','Sign of y matches x'),('outer','Balanced','Both signs of y'),('binding','Binding','Equal signs win')]):
 top=300+i*356
 txt(44,top+93,desc,33,b=True)
 txt(44,top+149,note,23,muted)
 train,labels=fixture(task,False)
 if i==1:
  train=t.cat([train,train*t.tensor([1.,-1.,1.])]);labels=labels.repeat(2)
 for j,(key,name) in enumerate([('additive','Separate bends'),('bend','Projected bend'),('product','Product'),('experts','Two experts')]):
  left=321+j*349
  if i==0:txt(left+s/2,250,name,30,ink,True,'mm')
  w=t.tensor((b if i==1 else a)[task+'_'+key])
  score=logits(w,z,key)[0].reshape(s,s).numpy()
  m=np.tanh(abs(score[:,:,None])/3)
  rgb=(1-m)*252+m*colors[(score>0).astype(int)]
  im.paste(Image.fromarray(rgb.astype(np.uint8)),(left,top))
  p.rectangle((left,top,left+s,top+s),outline='#a4b6c4')
  for x0,y0 in [(left+s/2,top),(left,top+s/2)]:
   p.line((x0,y0,x0+(s if x0==left else 0),y0+(s if y0==top else 0)),fill='#94aaa9')
  for index in list(range(0,len(train),16)):
   for k in range(index,index+4):
    h,g,_=train[k];u=left+(1+h.item())*(s-1)/2;v=top+(1-g.item())*(s-1)/2
    p.ellipse((u-4,v-4,u+4,v+4),fill=tuple(colors[int(labels[k]>0)]),outline='white',width=1)
  pred=(logits(w,train,key)[0]*labels>0).double().mean()
  txt(left+s/2,top+s+26,f'Train accuracy   {100*pred:.0f}%',23,muted,False,'mm')
txt(54,1405,'First training start across all panels. Predictions away from the training circles need independent tests.',27,ink,True)
im.save('surfaces.png');im.resize((860,730),Image.Resampling.LANCZOS).save('small.png')
