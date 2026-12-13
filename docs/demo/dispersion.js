(() => {
  const el = name => document.getElementById('disp-' + name);
  const slider = el('gap');
  if (!slider) return;
  function update() {
    const k = Number(slider.value);
    el('distance').textContent = k + (k === 1 ? ' point' : ' points');
    el('low').textContent = (50 - k) + '%';
    el('high').textContent = (50 + k) + '%';
    el('left').setAttribute('width', 3.95 * (50 - k));
    el('right').setAttribute('width', 3.95 * (50 + k));
    el('cost').textContent = (-0.5 * Math.log1p(-(k * k) / 2500)).toFixed(4);
  }
  slider.addEventListener('input', update);
  update();
})();
