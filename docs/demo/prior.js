(() => {
  const box = document.getElementById('key-preference');
  if (!box) return;
  const slider=box.querySelector('input');
  const bars=[...box.querySelectorAll('rect')], labels=[...box.querySelectorAll('[data-value]')];
  const keys=[-1,0,1];
  function soft(s) {
    const a=s.map(Math.exp), z=a.reduce((a,b)=>a+b);
    return a.map(x=>x/z);
  }
  function show() {
    const b=Number(slider.value)/100;
    const q=-.4, raw=q+.8*Math.abs(q+b), moved=q+b+.8*Math.abs(q+b);
    const [p,r,t]=[soft(keys.map(k=>k*raw)),soft(keys.map(k=>k*moved)),soft(keys.map(k=>k*moved-b*k))];
    const kl=p.reduce((v,x,i)=>v+(x-r[i])*Math.log(x/r[i]),0);
    const fixed=p.reduce((v,x,i)=>v+(x-t[i])*Math.log(x/t[i]),0);
    [p,r,t].flat().forEach((x,i)=>{
      bars[i].setAttribute('width',String(152*x));
      labels[i].textContent=(100*x).toFixed(1)+'%';
    });
    box.querySelector('output').textContent='Offset '+b.toFixed(2)+' · Symmetric KL before correction '+kl.toFixed(3)+' nats · After correction '+fixed.toFixed(3)+' nats';
  }
  slider.addEventListener('input',show);
  show();
})();
