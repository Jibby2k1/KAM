(() => {
  const el = id => document.getElementById(id);
  const range = el('credit-k');
  if (!range) return;
  const ctx = el('credit-field').getContext('2d');
  const coral = '#ffa87d', mint = '#6fe0c5', white = '#edf2fc';
  function label(text,x,y,size=21,color=white) {
    ctx.fillStyle=color;
    ctx.font='500 '+size+'px system-ui';
    ctx.fillText(text,x,y);
  }
  function draw() {
    const k=Number(range.value), a=.5+k, b=.5-k;
    el('credit-k-value').textContent=k.toFixed(2);
    ctx.fillStyle='#0e192c';
    ctx.fillRect(0,0,840,420);
    label('Extra score off the path',42,42,23);
    for(let i=0;i<150;i++) for(let j=0;j<150;j++) {
      const x=i/149, y=j/149;
      const h=6*k*(x-y)*x*(1-x);
      ctx.globalAlpha=Math.min(1,Math.abs(h)*2.25);
      ctx.fillStyle=h<0?coral:mint;
      ctx.fillRect(50+2*i,360-2*j,2,2);
    }
    ctx.globalAlpha=1;
    ctx.strokeStyle='#8296b5';
    ctx.strokeRect(50,62,300,300);
    ctx.strokeStyle=white; ctx.lineWidth=2;
    ctx.beginPath();ctx.moveTo(50,362);ctx.lineTo(350,62);ctx.stroke();
    for(const x of [50,350]) for(const y of [62,362]){
      ctx.fillStyle=white;ctx.beginPath();ctx.arc(x,y,5,0,Math.PI*2);ctx.fill();
    }
    label('y',19,208);label('x',189,386);
    label('−  lower',47,407,19,coral);label('+  higher',242,407,19,mint);
    label('Credit for the first component',425,76,23);
    for(const [y,name,v] of [[152,'Average over swaps',.5],[260,'Integrated slope',a]]) {
      label(name,425,y-16);label(Math.round(100*v)+'%',738,y-16,21,mint);
      ctx.fillStyle='#334867';ctx.fillRect(425,y,365,30);
      ctx.fillStyle=mint;ctx.fillRect(425,y,365*v,30);
      ctx.fillStyle=white;ctx.fillRect(607,y-4,2,38);
    }
    label('Total change along the line = 1',425,363,21);
    el('credit-out').textContent='Along the diagonal, the first component gets '+a.toFixed(2)+' and the second gets '+b.toFixed(2)+'. The swap estimate stays at 0.50 each.';
  }
  range.addEventListener('input',draw);
  draw();
})();
