(() => {
  const root = document.getElementById('weight-swaps');
  if (!root) return;
  const input = root.querySelector('input');
  const out = root.querySelector('output');
  function update() {
    const q = Number(input.value) / 100;
    const first = Math.log(0.5 / q);
    const second = Math.log(0.5 / (1 - q));
    const show = x => Math.abs(x) < 0.00005 ? '0.0000' : x.toFixed(4);
    out.textContent = 'Edited forecast ' + input.value + '% / ' + (100 - input.value) +
      '%. Loss change if the first token appears ' + show(first) +
      ' nats. If the second appears ' + show(second) +
      ' nats. Their average under the original forecast is ' + show((first + second) / 2) + ' nats (KL).';
  }
  input.addEventListener('input', update);
  update();
})();
