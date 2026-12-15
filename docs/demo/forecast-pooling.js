(() => {
  const el = id => document.getElementById('forecast-' + id);
  const first = el('first'), second = el('second');
  function render() {
    const p = Number(first.value) / 100;
    const q = Number(second.value) / 100;
    const mean = (p + q) / 2;
    const before = -(Math.log(p) + Math.log(q)) / 2;
    const after = -Math.log(mean);
    for (const [name, value] of [['first', p], ['second', q], ['average', mean]]) {
      el(name + '-value').textContent = Number((value * 100).toFixed(1)) + '%';
      el(name + '-bar').value = value;
    }
    el('loss').textContent = 'Mean loss falls from ' + before.toFixed(3) + ' to ' +
      after.toFixed(3) + ' nats. Averaging saves ' + Math.max(0, before - after).toFixed(3) +
      ' nats per prediction.';
    if (p === q) el('loss').textContent = 'Both forecasts agree. Mean loss stays at ' +
      before.toFixed(3) + ' nats. Averaging saves zero.';
  }
  first.addEventListener('input', render);
  second.addEventListener('input', render);
  render();
})();
