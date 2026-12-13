(() => {
  const el = id => document.getElementById('prior-' + id);
  const root = el('mean-lab');
  if (!root) return;
  const middle = el('middle'), offset = el('offset');
  function update() {
    const m = Number(middle.value), b = Number(offset.value);
    const raw = [3 + b, m + b, 4 + b];
    const avg = (7 + m) / 3;
    const online = [0, raw[1] - raw[0], raw[2] - (raw[0] + raw[1]) / 2];
    const offline = raw.map(x => (x - b) - avg);
    const energy = xs => xs.reduce((v,x) => v + x*x, 0);
    el('m-value').textContent = m;
    el('o-value').textContent = b;
    const elements = [];
    const label = (x,y,t) => elements.push('<text x="'+x+'" y="'+y+'" fill="var(--ink)" font-size="16">'+t+'</text>');
    [1,2,3].forEach((i,j) => label(126+147*j,20,'Position '+i));
    [raw,online,offline].forEach((row,i) => {
      const y = 56+i*60;
      label(4,y+5,['Raw','Running','Offline'][i]);
      row.forEach((v,j) => {
        const x = 150+j*147;
        const dx = v*8;
        elements.push('<rect x="'+(x+Math.min(0,dx))+'" y="'+(y-10)+'" width="'+Math.abs(dx)+'" height="20" fill="'+(v<0?'var(--link)':'var(--success)')+'"/>');
        elements.push('<path d="M'+x+' '+(y-13)+'v26" stroke="var(--muted)"/>');
        label(x-17,y+31,Number(v.toFixed(2)));
      });
    });
    el('chart').innerHTML = elements.join('');
    const a = energy(online), d = ((m-3)**2 + (m-4)**2 + 1) / 3;
    el('totals').textContent = 'The squared shifts sum to '+a.toFixed(2)+' using the past and '+d.toFixed(2)+' offline. The ratio is '+(a/d).toFixed(2)+'×.';
  }
  [middle,offset].forEach(e => e.addEventListener('input',update));
  update();
  root.hidden = false;
})();
