(() => {
  const input = document.getElementById('tilt-strength');
  if (!input) return;
  const put = (id, x) => { document.getElementById('tilt-' + id).textContent = x; };
  function draw() {
    const t = Number(input.value) / 100;
    const z = 0.2 * Math.exp(t) + 0.8;
    const p = 0.2 * Math.exp(t) / z;
    put('value', t.toFixed(2));
    put('percent', (100 * p).toFixed(1) + '%');
    put('lift', (0.8 * t).toFixed(3));
    put('cost', (Math.log(z) - 0.2 * t).toFixed(3));
    put('net', (t - Math.log(z)).toFixed(3));
    document.getElementById('tilt-bar').setAttribute('width', String(400 * p));
  }
  input.addEventListener('input', draw);
  draw();
})();
