(() => {
  const el = id => document.getElementById(id);
  const bias = el('local-bias');
  const weight = el('local-weight');
  if (!bias || !weight) return;
  const render = () => {
    const b = Number(bias.value);
    const t = Number(weight.value);
    const z = 1.4 + b;
    const mean = 0.6 + b;
    const show = n => Math.abs(n) < 0.01 ? '0.0' : n.toFixed(1);
    el('local-math').textContent =
      `Bias ${show(b)} · Current ${show(z)} · Typical ${show(mean)} · Difference 0.8 · Weight ${t.toFixed(2)}`;
    for (const [id, adjustment] of [['local-original', z], ['local-centered', z - mean]]) {
      const probability = 1 / (1 + 3 * Math.exp(-t * adjustment));
      el(id).value = probability;
      el(id + '-pct').textContent = (100 * probability).toFixed(1) + '%';
    }
  };
  bias.addEventListener('input', render);
  weight.addEventListener('input', render);
  render();
})();
