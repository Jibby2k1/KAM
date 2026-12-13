(() => {
  const el = name => document.getElementById('article-' + name);
  const slider = el('hits');
  if (!slider) return;
  function render() {
    const h = Number(slider.value);
    const mass = Array.from({length: 11}, (_, i) =>
      (0.2 + 0.04 * i) ** h * (0.6 - 0.04 * i) ** (10 - h));
    const total = mass.reduce((a, b) => a + b, 0);
    let mean = 0;
    mass.forEach((v, i) => {
      const p = v / total;
      const bar = el('bar-' + i);
      bar.setAttribute('height', 240 * p);
      bar.setAttribute('y', 175 - 240 * p);
      mean += p * i / 10;
    });
    el('number').textContent = h + ' of 10';
    el('share').textContent = (100 * mean).toFixed(1) + '%';
  }
  slider.addEventListener('input', render);
  render();
})();
