(() => {
  const el = name => document.getElementById('predgap-' + name);
  const input = el('input');
  if (!input) return;
  function render() {
    const d = Number(input.value);
    const p = .7;
    const normalizer = Math.log1p(p * Math.expm1(d));
    const q = p * Math.exp(d - normalizer);
    const kl = normalizer - p*d;
    const linear = (p - 1)*d;
    const net = kl + linear;
    const values = [kl,linear,net];
    el('q').textContent = (100*q).toFixed(1) + '%';
    el('value').textContent = d.toFixed(1);
    for (const [i,v] of values.entries()) {
      const rect = el('bar'+i);
      rect.setAttribute('x', String(345+Math.min(v,0)*194));
      rect.setAttribute('width', String(194*Math.abs(v)));
      el('num'+i).textContent = v.toFixed(3);
    }
    el('summary').textContent = d === 0 ? 'The distributions agree.' :
      (net < 0 ? 'The observed token became more likely. Its loss fell.' :
      'The observed token became less likely. Its loss rose.');
  }
  input.addEventListener('input', render);
  render();
})();
