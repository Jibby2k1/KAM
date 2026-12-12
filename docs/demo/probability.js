(() => {
  const slider = document.querySelector('#kam-rival-share');
  if (!slider) return;
  function render() {
    const b = Number(slider.value) / 100;
    const c = 0.4 - b;
    document.getElementById('kam-rival-values').textContent =
      'B ' + b.toFixed(2) + ' · C ' + c.toFixed(2) +
      ' · logit gradient (−0.40, ' + b.toFixed(2) + ', ' + c.toFixed(2) + ')';
    document.getElementById('kam-rival-b').setAttribute('width', String(500 * b));
    document.getElementById('kam-rival-c').setAttribute('width', String(500 * c));
  }
  slider.addEventListener('input', render);
  render();
})();
