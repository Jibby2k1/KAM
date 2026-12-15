(() => {
  const get = id => document.getElementById('qc-' + id);
  const slider = get('offset');
  if (!slider) return;
  const probability = q => 100 / (1 + Math.exp(-2 * q));
  function update() {
    const c = Number(slider.value);
    const base = c - 1;
    const branch = Math.abs(base + 4 - c) - c;
    get('value').textContent = c.toFixed(2);
    get('sum').textContent = base.toFixed(2) + ' + (' + branch.toFixed(2) + ') = ' + (base + branch).toFixed(2);
    for (const [id, q] of [['full', base + branch], ['off', base]]) {
      const p = probability(q);
      get(id).style.width = p + '%';
      get(id + '-text').textContent = p.toFixed(1) + '%';
    }
    get('choice').textContent = base === 0 ? 'The keys tie after deletion.' :
      'After deletion the ' + (base > 0 ? 'positive' : 'negative') + ' key wins.';
  }
  slider.addEventListener('input', update);
  update();
})();
