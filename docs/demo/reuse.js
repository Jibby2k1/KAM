(() => {
  const slider = document.getElementById('reuse-slider');
  const output = document.getElementById('reuse-output');
  if (!slider || !output) return;
  function update() {
    const t = Number(slider.value) / 100;
    const a = .7 + .2 * t;
    const b = .4 + .4 * t;
    const loss = -Math.log(a * (1 - b)) / 2;
    const gap = loss - Math.log(2);
    const verdict = Math.abs(gap) < .0005 ? 'Tied with chance to three decimals.' :
      gap > 0 ? 'Worse than guessing 50%.' : 'Better than guessing 50%.';
    output.textContent = 'Repeat chances of ' + (a * 100).toFixed(1) + '% and ' +
      (b * 100).toFixed(1) + '%. Mean loss is ' + loss.toFixed(3) + ' nats. ' + verdict;
  }
  slider.addEventListener('input', update);
  update();
})();
