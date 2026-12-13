(() => {
  const el = id => document.getElementById('kam-' + id);
  const slider = el('sharpness');
  function render() {
    const k = Number(slider.value) / 100;
    const p = 1 / (1 + Math.exp(-k));
    el('factor').textContent = k.toFixed(2);
    el('first').style.width = (100*p) + '%';
    [p, 1-p].forEach((v, i) => {
      el('prob'+(i+1)).textContent = (100*v).toFixed(1) + '%';
      el('cost'+(i+1)).textContent = (-Math.log(v)).toFixed(3);
    });
  }
  slider.addEventListener('input', render);
  render();
})();
