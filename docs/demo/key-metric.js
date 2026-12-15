(() => {
  const el = id => document.getElementById('km-' + id);
  const slider = el('angle');
  if (!slider) return;
  function draw() {
    const a = Number(slider.value) * Math.PI / 180;
    const x = 2 * Math.cos(a), y = 2 * Math.sin(a);
    const p = 1 / (1 + Math.exp(-2 * y));
    const kl = Math.log(Math.cosh(y));
    el('arrow').setAttribute('x2', 140 + 50 * x);
    el('arrow').setAttribute('y2', 130 - 50 * y);
    el('first').setAttribute('width', 300 * p);
    el('second').setAttribute('width', 300 * (1 - p));
    el('a').textContent = 'A   ' + (100 * p).toFixed(1) + '%';
    el('b').textContent = 'B   ' + (100 * (1 - p)).toFixed(1) + '%';
    el('angle-label').textContent = slider.value + '°';
    el('result').textContent = 'Score changes ' + (x + y).toFixed(2) + ' and ' +
      (x - y).toFixed(2) + '  ·  Exact KL ' + kl.toFixed(3) +
      ' nats  ·  Quadratic estimate ' + (y * y / 2).toFixed(3);
  }
  slider.addEventListener('input', draw);
  draw();
})();
