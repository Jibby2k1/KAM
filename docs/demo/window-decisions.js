(() => {
  const lab = document.getElementById('window-decisions');
  if (!lab) return;
  const boxes = Array.from(lab.querySelectorAll('input'));
  const output = lab.querySelector('output');
  function show() {
    const changes = [-4, -2, 1];
    const saved = -changes.reduce((total, x, i) => total + (boxes[i].checked ? x : 0), 0);
    const advantage = saved - 5;
    output.textContent = 'Your saving is ' + saved + '. Cost of mistakes is ' + (6 - saved) +
      '. Compared with always switching you ' + (advantage === 0 ? 'tie.' :
      (advantage > 0 ? 'gain ' : 'lose ') + Math.abs(advantage) + '.');
  }
  lab.addEventListener('change', show);
  show();
})();
