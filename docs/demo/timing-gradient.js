(() => {
  const get = id => document.getElementById(id);
  const size = get('timing-size'), angle = get('timing-angle');
  if (!size || !angle) return;
  const g = get('timing-step').getContext('2d');
  const white='#f4f7fa', blue='#9cbce9', mint='#67e4bf', gold='#ffc079';
  function line(x,y,X,Y,color,w=2) {
    g.strokeStyle=color; g.lineWidth=w; g.beginPath(); g.moveTo(x,y); g.lineTo(X,Y); g.stroke();
  }
  function arrow(x,y,X,Y,color) {
    if (Math.hypot(X-x,Y-y)<1) return;
    const a=Math.atan2(Y-y,X-x);
    line(x,y,X,Y,color,4);
    for(const s of [-1,1]) line(X,Y,X-10*Math.cos(a+s*.45),Y-10*Math.sin(a+s*.45),color,3);
  }
  function label(text,x,y,color=white,px=20) {
    g.font='500 '+px+'px system-ui'; g.fillStyle=color; g.fillText(text,x,y);
  }
  function draw() {
    const l=Number(size.value)/100, theta=Number(angle.value)*Math.PI/180;
    const a=1+l*Math.cos(theta), b=l*Math.sin(theta), length=Math.hypot(a,b);
    const pct=x=>(100*x).toFixed(2)+'%';
    get('timing-size-value').textContent=size.value+'%';
    get('timing-angle-value').textContent=angle.value+'°';
    g.fillStyle='#0e192c';g.fillRect(0,0,820,420);
    const x=110,y=242,r=135;
    g.strokeStyle='#5e7190';g.lineWidth=1.7;g.setLineDash([4,5]);
    g.beginPath();g.arc(x,y,r,-Math.PI/2,Math.PI/2);g.stroke();
    g.beginPath();g.arc(x+r,y,r*l,Math.PI,2*Math.PI);g.stroke();
    g.setLineDash([]);
    label('Step geometry',32,40,white,23);
    label('Original',32,78,blue,18); label('Extra',142,78,gold,18);label('Combined',220,78,mint,18);
    line(38,y,405,y,'#617591',1);
    arrow(x,y,x+r,y,blue);arrow(x+r,y,x+r*a,y-r*b,gold);arrow(x,y,x+r*a,y-r*b,mint);
    g.fillStyle=white;g.beginPath();g.arc(x+r*a/length,y-r*b/length,6,0,Math.PI*2);g.fill();
    label('White dot = same step length',32,397,white,18);
    label('Predicted loss decrease',438,40,white,23);
    label('100% = original update',438,78,blue,18);
    for(const [title,v,t,color] of [['Same learning rate',a,135,mint],['Same length',a/length,245,white]]) {
      label(title,438,t);label(pct(v),704,t,color,18);
      g.fillStyle='#293f59';g.fillRect(438,t+16,340,28);
      g.fillStyle=color;g.fillRect(438,t+16,v*170,28);
      line(608,t+10,608,t+50,gold);
    }
    label('Worst case at this size',438,352,blue,18);
    label(pct(Math.sqrt(1-l*l))+' at equal length',438,387,white,21);
    get('timing-caption').textContent='The combined step retains '+pct(a)+' of the original first-order decrease at the same learning rate and '+pct(a/length)+' after matching the length.';
  }
  for(const input of [size,angle])input.addEventListener('input',draw);
  draw();
})();
