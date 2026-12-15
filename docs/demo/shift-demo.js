(() => {
  const element = key => document.getElementById('drift-' + key);
  const slider = element('shift');
  if (!slider) return;
  const show = x => (x < 0 ? '−' : '+') + Math.abs(x).toFixed(2);
  function update() {
    const shift = Number(slider.value);
    element('value').textContent = shift.toFixed(2);
    for (const [key, gap] of [['a', 3 - shift], ['b', 1 - shift]]) {
      const text = (100 / (1 + Math.exp(-gap))).toFixed(1) + '%';
      element('bar-' + key).style.width = text;
      element('prob-' + key).textContent = text;
    }
    element('readout').textContent = 'The gaps are ' + show(3 - shift) + ' and ' + show(1 - shift) + '. Their difference stays at 2.';
  }
  slider.addEventListener('input', update);
  update();
})();
