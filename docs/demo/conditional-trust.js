(() => {
  const slider = document.getElementById('ct-slider');
  const probs = document.getElementById('ct-probs');
  const bar = document.getElementById('ct-bar');
  const explain = document.getElementById('ct-explain');
  if (!slider || !probs || !bar || !explain) return;
  function update() {
    const q = Number(slider.value);
    const g = 10 - q;
    const share = 100 * q / (q + g);
    slider.setAttribute('aria-valuetext', q + ' percent');
    probs.textContent = 'Decoder ' + q + '%, table ' + g + '%. The average stays at 5% and the loss stays at 2.996 nats.';
    bar.style.width = share + '%';
    explain.textContent = q + ' / (' + q + ' + ' + g + ') = ' + share + '% of the direct gradient. Move the slider to change who gets credit.';
  }
  slider.addEventListener('input', update);
  update();
})();
