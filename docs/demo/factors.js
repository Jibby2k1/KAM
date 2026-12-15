(() => {
  const get = id => document.getElementById('cf-' + id);
  const slider = get('scale');
  if (!slider) return;
  function update() {
    const v = Number(slider.value) / 100, c = 2 / v;
    const a = (c - 1)*(v + 1)/2, b = (v - 1)*(c + 1)/2;
    get('v').textContent = v.toFixed(2);
    get('c').textContent = c.toFixed(2);
    get('out').textContent = 'Output weight ' + (100*a).toFixed(1) + '%';
    get('in').textContent = 'Input weight ' + (100*b).toFixed(1) + '%';
    get('a').setAttribute('width',330*a);
    get('b').setAttribute('width',330*b);
  }
  slider.addEventListener('input',update);
  update();
})();
