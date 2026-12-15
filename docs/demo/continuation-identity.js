(() => {
  const slider = document.getElementById('continuation-weight');
  const swap = document.getElementById('continuation-swap');
  const output = document.getElementById('continuation-output');
  const bar = document.getElementById('continuation-prob');
  function render() {
    const p = Number(slider.value) / 100;
    const a = swap.checked ? 1 - p : p;
    const entropy = -p * Math.log(p) - (1 - p) * Math.log1p(-p);
    const blend = (.5 + a) / 2;
    bar.value = blend;
    output.textContent = 'Table entropy ' + entropy.toFixed(3) + ' nats · Blend probability of A ' + (100 * blend).toFixed(1) + '% · Loss ' + (-Math.log(blend)).toFixed(3) + ' nats';
    slider.setAttribute('aria-valuetext', Math.round(100*p) + '% on the favored token');
  }
  slider.addEventListener('input', render);
  swap.addEventListener('change', render);
  render();
})();
