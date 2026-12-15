(() => {
  const lab = document.getElementById('tilt-lab');
  if (!lab) return;
  const get = key => lab.querySelector('[data-' + key + ']');
  const pct = x => (100 * x).toFixed(1) + '%';
  function update() {
    const k = Number(get('factor').value) / 100;
    get('rule').textContent = 'Amber × ' + k.toFixed(2) + '   ·   Purple × ' + (1/k).toFixed(3);
    const values = [[4,5,1],[4,5*k,1/k],[4,1,5],[4,k,5/k]];
    const correct = [];
    get('bars').innerHTML = values.map(([a,b,c], i) => {
      const sum = a+b+c, y = [6,39,87,120][i];
      correct.push(a/sum);
      let x = 82;
      const row = [a,b,c].map((v,j) => {
        const w = v*318/sum, color = ['#16867c','#db9025','#8c70ba'][j];
        const rect = '<rect x="'+x+'" y="'+y+'" width="'+w+'" height="22" fill="'+color+'"/>';
        x += w;
        return rect;
      });
      return row.join('') + '<text x="410" y="'+(y+16)+'" fill="currentColor" font-size="14">'+pct(a/sum)+'</text>';
    }).join('');
    get('output').textContent = 'After the same edit A gives the correct word ' + pct(correct[1]) +
      ' and B gives it ' + pct(correct[3]) + '.';
  }
  lab.addEventListener('input', update);
  update();
})();
