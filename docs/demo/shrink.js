(() => {
  const node = id => document.getElementById('shrink-' + id);
  const slider = node('step');
  if (!slider) return;
  function draw() {
    const t = Number(slider.value) / 100;
    const gain = 4*t - 40*t*t;
    node('amount').textContent = slider.value + '%';
    node('linear').setAttribute('width', 12*4*t);
    node('cost').setAttribute('width', 12*40*t*t);
    node('answer').textContent = 'Direction gain ' + (4*t).toFixed(3) + ' − movement cost ' +
      (40*t*t).toFixed(3) + ' = ' + gain.toFixed(3) + ' units saved';
  }
  slider.addEventListener('input', draw);
  draw();
})();
