(() => {
  const el = name => document.getElementById('go-' + name);
  const percent = p => (100 * p).toFixed(2) + '%';
  function draw() {
    const shift = Number(el('offset').value);
    const p = 1 / (1 + Math.exp(-shift) / 4);
    const q = 1 - p;
    const probs = [.75*p, .25*p, .8*q, .2*q];
    el('number').textContent = shift.toFixed(2);
    el('new').setAttribute('width', 556 * p);
    el('old').setAttribute('x', 12 + 556 * p);
    el('old').setAttribute('width', 556 * q);
    el('p').textContent = 'New ' + percent(p);
    el('q').textContent = 'Familiar ' + percent(q);
    probs.forEach((v,i) => {
      el('bar'+i).setAttribute('width',435*v);
      el('num'+i).textContent = percent(v);
    });
    const winner = probs[0] > probs[2] ? 'cat' : 'the';
    el('answer').textContent = 'The model picks “' + winner + '”. If “cat” follows, the loss is ' +
      (-Math.log(p)).toFixed(3) + ' for choosing the group plus ' + (-Math.log(.75)).toFixed(3) +
      ' for choosing within it, giving ' + (-Math.log(probs[0])).toFixed(3) + ' nats before rounding.';
  }
  el('offset').addEventListener('input',draw);
  draw();
})();
