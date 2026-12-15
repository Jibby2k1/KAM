(() => {
  const get = name => document.getElementById('cycle-' + name);
  const slider = get('control');
  function update() {
    const c = Number(slider.value);
    const sum = 5 + c;
    const gaps = [3, 2, c].map(x => (x - sum / 3).toFixed(2));
    get('ab').textContent = 'A → B  3';
    get('bc').textContent = 'B → C  2';
    get('ca').textContent = 'C → A  ' + c;
    get('result').textContent = (c > 0 ? 'The ranking loops.' : sum ? 'The gaps disagree without a strict ranking loop.' : 'The gaps agree.') +
      ' The sum is ' + sum + '. The closest consistent gaps in order are ' + gaps.join(', ') + ' (rounded).';
  }
  slider.addEventListener('input', update);
  update();
})();
