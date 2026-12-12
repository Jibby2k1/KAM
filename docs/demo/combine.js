(() => {
  const lab = document.getElementById("combine-lab");
  if (!lab) return;
  const boxes = Array.from(lab.querySelectorAll('input[type=checkbox]'));
  const scale = lab.querySelector('input[type=range]');
  const rows = Array.from(lab.querySelectorAll('[data-name]'));
  const query = lab.querySelector('select');
  function draw() {
    const strength = Number(scale.value);
    const counts = rows.map(row => boxes.filter((box, i) =>
      box.checked && row.dataset.name[i+2] === query.value[i+2]).length);
    const weights = counts.map(c => Math.exp(c*strength));
    const sum = weights.reduce((a,b) => a+b);
    const correct = rows.findIndex(row => row.dataset.name === query.value);
    rows.forEach((row,i) => {
      const fraction = weights[i]/sum;
      row.querySelector('b').textContent = (i===correct ? '+1' : '−1');
      row.querySelector('meter').value = fraction;
      row.querySelector('span').textContent = (100*fraction).toFixed(1)+'%';
    });
    const share = weights[correct]/sum;
    const ties = counts.filter(c => c===counts[correct]).length;
    const status = ties>1 ? ties+' names match every selected letter.' :
      'Only the requested name matches every selected letter.';
    lab.querySelector('output').textContent = status+' Its weight is '+(share*100).toFixed(2)+'%. '+
      (share>0.5 ? 'It outweighs all three opposing values.' : 'It needs more than half the weight to win.');
    lab.querySelector('strong').textContent = strength.toFixed(2);
  }
  lab.addEventListener('input',draw);
  draw();
})();
