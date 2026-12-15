(() => {
  const box=document.getElementById('four-corners');
  if (!box) return;
  const slider=box.querySelector('input'), g=box.querySelector('canvas').getContext('2d');
  function draw() {
    const t=Number(slider.value)*Math.PI/180;
    const a=Math.cos(t)/Math.SQRT2,b=Math.sin(t)/Math.SQRT2;
    const value=(x,y)=>Math.abs(a*x+b*y);
    for(let i=0;i<120;i++) for(let j=0;j<120;j++) {
      const s=value(i/59.5-1,1-j/59.5);
      g.fillStyle='rgb('+[16+230*s,40+176*s,66+72*s].map(Math.round).join(',')+')';
      g.fillRect(4*i,4*j,4,4);
    }
    g.font='bold 27px system-ui'; g.textAlign='center'; g.textBaseline='middle';
    for (const x of [-1,1]) for (const y of [-1,1]) {
      const u=240+x*191,v=240-y*201;
      g.fillStyle='white';g.fillRect(u-40,v-24,80,48);
      g.fillStyle='#102841';g.fillText(value(x,y).toFixed(2),u,v);
    }
    const d=value(1,1),e=value(1,-1);
    box.querySelector('output').textContent=slider.value+'° · Diagonals '+d.toFixed(3)+' and '+e.toFixed(3)+' · Best additive RMS error '+(Math.abs(d-e)/2).toFixed(3);
  }
  slider.addEventListener('input',draw);
  draw();
})();
