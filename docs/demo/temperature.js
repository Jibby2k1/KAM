(() => {
  const get = key => document.getElementById('kt-' + key);
  function draw() {
    const b = Number(get('scale').value);
    const p = 1 / (1 + Math.exp(-b));
    const q = (7 * p + 0.1) / 8;
    get('value').textContent = b.toFixed(2);
    get('base').setAttribute('width', 360 * p);
    get('blend').setAttribute('width', 360 * q);
    get('blend').setAttribute('fill', q < .5 ? '#c46537' : '#118278');
    get('p').textContent = (100 * p).toFixed(2) + '%';
    get('q').textContent = (100 * q).toFixed(2) + '%';
    get('answer').textContent = 'The model picks A. With counts, ' +
      (q < .5 ? 'B wins.' : 'A wins.') + ' If A occurs, the model alone pays ' +
      (-Math.log(p)).toFixed(3) + ' nats and the mixture pays ' + (-Math.log(q)).toFixed(3) + '.';
  }
  get('scale').addEventListener('input', draw);
  draw();
})();
