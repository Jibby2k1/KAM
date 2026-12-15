(() => {
  const el = name => document.getElementById('rq-' + name);
  if (!el('bend')) return;
  const rows = [-1, 0, 1].map(x => {
    const item = document.createElement('p');
    const caption = document.createElement('span');
    const track = document.createElement('span');
    const bar = document.createElement('span');
    track.style.cssText = 'display:block;background:var(--line);border-radius:4px;overflow:hidden';
    bar.style.cssText = 'display:block;height:10px;background:var(--link)';
    track.append(bar);
    item.append(caption, track);
    el('rows').append(item);
    return {x, caption, bar};
  });
  function draw() {
    const b = Number(el('bend').value);
    const t = Number(el('scale').value);
    el('b').textContent = b.toFixed(2);
    el('t').textContent = t.toFixed(1);
    for (const {x, caption, bar} of rows) {
      const gap = b * Math.abs(x) - 0.25;
      const p = 1 / (1 + Math.exp(-t * gap));
      const h = -p * Math.log(p) - (1 - p) * Math.log1p(-p);
      const winner = gap === 0 ? 'Tie' : gap > 0 ? 'A wins' : 'B wins';
      caption.textContent = 'x = ' + x + ' · ' + winner + ' · ' + (100*p).toFixed(2) + '% on A · H = ' + h.toFixed(3);
      bar.style.width = 100*p + '%';
    }
  }
  for (const name of ['bend', 'scale']) el(name).addEventListener('input', draw);
  draw();
})();
