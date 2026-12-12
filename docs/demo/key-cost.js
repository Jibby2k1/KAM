(() => {
  const slider = document.getElementById('cost-value');
  if (!slider) return;
  function redraw() {
    const g = Number(slider.value);
    const z = Math.exp(-g / 2);
    const middle = 1 / (1 + 2*z);
    const side = z * middle;
    const values = [side, middle, side];
    const paths = [];
    for (let j=0; j<=100; j++) {
      const t = j/50-1;
      paths.push((j ? 'L' : 'M') + (60+3.6*j) + ' ' + (90+54*g*t*t));
    }
    document.getElementById('cost-curve').setAttribute('d',paths.join(' '));
    values.forEach((p,i) => {
      const y = 90 + (i===1 ? 0 : 54*g);
      document.getElementById('cost-point-'+i).setAttribute('cy',y);
      document.getElementById('cost-label-'+i).textContent = (100*p).toFixed(1)+'%';
    });
    document.getElementById('cost-message').textContent =
      'Gate ' + g.toFixed(2) + (g>0 ? ' favors the middle key.' : g<0 ? ' favors the two outer keys.' : ' gives all three keys equal weight.');
  }
  slider.addEventListener('input',redraw);
  redraw();
})();
