(() => {
  const box = document.getElementById('boundary-crossing');
  if (!box) return;
  const slider = box.querySelector('input');
  const target = box.querySelector('output');
  const line = box.querySelector('[data-moving]');
  const band = box.querySelector('[data-band]');
  function show() {
    const v = Number(slider.value) / 100;
    const x = 200 - 400*v;
    line.setAttribute('x1', x);
    line.setAttribute('x2', x);
    band.setAttribute('x', Math.min(120,x));
    band.setAttribute('width', Math.abs(120-x));
    const mixture = (.2 + Math.abs(v))/2;
    const midpoint = Math.abs((.2+v)/2);
    target.textContent = 'Late distance with sign ' + v.toFixed(3) +
      ' · Average response ' + mixture.toFixed(3) +
      ' · Midpoint response ' + midpoint.toFixed(3) +
      ' · Gap ' + (mixture-midpoint).toFixed(3);
  }
  slider.addEventListener('input',show);
  show();
})();
