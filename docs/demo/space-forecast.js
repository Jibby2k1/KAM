(() => {
  const el = name => document.getElementById('sf-' + name);
  if (!el('panel')) return;
  const counts = {abs:[37937,233,230,0], kube:[14838,81,81,0], fit:[520997,13403,13395,66605]};
  const base = 80008/614400;
  const rows = ['After another token', 'After a space', 'Total gain'].map(name => {
    const p = document.createElement('p');
    const label = document.createElement('span');
    const track = document.createElement('span');
    const bar = document.createElement('span');
    track.style.cssText = 'display:block;position:relative;height:14px;background:linear-gradient(90deg,var(--panel) 49.85%,var(--muted) 49.85% 50.15%,var(--panel) 50.15%)';
    bar.style.cssText = 'display:block;position:absolute;height:100%;border-radius:2px';
    track.append(bar);
    p.append(label,track);
    el('bars').append(p);
    return {name,label,bar};
  });
  const data = () => counts[el('panel').value];
  function draw() {
    const q = Number(el('rate').value);
    const [a,b,c,d] = data();
    const n = a+b+c+d;
    const gain = (x,y,r) => 1000*(x*Math.log((1-r)/(1-q))+y*Math.log(r/q))/n;
    const u = gain(a,b,13403/534400);
    const v = gain(c,d,66605/80000);
    const effects = [u,v,u+v];
    const limit = Math.max(120,...effects.map(Math.abs));
    el('value').textContent = (100*q).toFixed(3)+'%';
    el('count').textContent = d+' repeated spaces in '+(c+d)+' opportunities across '+n+' targets. Axis limits ±'+limit.toFixed(1)+'.';
    rows.forEach(({name,label,bar},i) => {
      const z = effects[i];
      const width = 50*Math.abs(z)/limit;
      label.textContent = name+'   '+(z>=0?'+':'')+z.toFixed(2);
      bar.style.left = (z<0 ? 50-width : 50)+'%';
      bar.style.width = width+'%';
      bar.style.background = z<0 ? '#c06132' : '#128474';
    });
  }
  el('panel').addEventListener('change',draw);
  el('rate').addEventListener('input',draw);
  el('base').addEventListener('click',()=>{el('rate').value=base;draw();});
  el('oracle').addEventListener('click',()=>{
    const [a,b,c,d] = data();
    el('rate').value=(b+d)/(a+b+c+d);
    draw();
  });
  el('rate').value=base;
  draw();
})();
