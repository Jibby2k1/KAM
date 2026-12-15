(() => {
  const el = key => document.getElementById('qt-' + key);
  const slider = el('share');
  if (!slider) return;
  function draw() {
    const s = Number(slider.value) / 100;
    const p = 25 * (1 - s) / (25 * (1 - s) + s);
    el('s').textContent = (s * 100).toFixed(2) + '%';
    el('two').style.width = (100 * p) + '%';
    el('four').style.width = (100 * (1 - p)) + '%';
    el('result').textContent = 'Two cycles ' + (100 * p).toFixed(1) + '%  ·  Four cycles ' + (100 * (1 - p)).toFixed(1) + '%';
    const paths = [[], [], []];
    for (let i = 0; i <= 360; ++i) {
      const t = i * Math.PI / 180;
      const a = Math.sqrt(1 - s) * Math.cos(2 * t);
      const b = -Math.sqrt(s) * Math.cos(4 * t) / 5;
      const v = Math.sqrt(s), w = Math.sqrt(1 - s);
      const full = ((v+w)*Math.abs(Math.cos(t))/2 + (v-w)*Math.abs(Math.sin(t))/2 - 2*v/Math.PI) * 3*Math.PI/4;
      [a,b,full].forEach((value,k) => paths[k].push((i ? 'L' : 'M') + (20 + 2*i) + ' ' + (134 - value*100).toFixed(3)));
    }
    ['wave2','wave4','full'].forEach((key,i) => el(key).setAttribute('d', paths[i].join(' ')));
    el('share').setAttribute('aria-valuetext',el('s').textContent + ' toward addition');
  }
  slider.addEventListener('input',draw);
  draw();
})();
