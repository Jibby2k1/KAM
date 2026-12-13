(() => {
  const byId = id => document.getElementById('trust-' + id);
  if (!byId('demo')) return;
  const path = [1, 1, -1];
  function render() {
    let logOdds = 0, bits = 0;
    const points = [[52, 67]];
    for (const sign of path) {
      const vote = 1 / (1 + 2 ** (-logOdds));
      bits -= Math.log2(0.5 + sign * 0.6 * (vote - 0.5));
      logOdds += sign * 2;
      points.push([52 + 32 * points.length, 122 - 110 / (1 + 2 ** (-logOdds))]);
    }
    let chart = '';
    for (const value of [0, 50, 100]) {
      const y = 122 - 1.1 * value;
      chart += `<path d="M52 ${y}H568" stroke="currentColor" opacity=".22"/><text x="45" y="${y+5}" text-anchor="end" fill="currentColor" font-size="13">${value}%</text>`;
    }
    chart += `<polyline points="${points.map(p => p.join(',')).join(' ')}" stroke="#168e91" stroke-width="3" fill="none"/>`;
    points.forEach(([x,y], i) => {
      chart += `<circle cx="${x}" cy="${y}" r="4" fill="#168e91"/><text x="${x}" y="144" fill="currentColor" text-anchor="middle" font-size="13">${i ? (path[i-1] > 0 ? 'S' : 'R') : 'Start'}</text>`;
    });
    byId('line').innerHTML = chart;
    byId('text').textContent = `State vote ${(100/(1+2**(-logOdds))).toFixed(2)}%. Prediction cost ${bits.toFixed(3)} bits. A fixed equal blend costs ${path.length} bits.` + (path.length === 16 ? ' Reset to try another sequence.' : '');
    byId('routine').disabled = byId('surprise').disabled = path.length >= 16;
  }
  for (const [id, sign] of [['routine',-1],['surprise',1],['clear',0]]) {
    byId(id).onclick = () => {
      if (!sign) path.length = 0;
      else if (path.length < 16) path.push(sign);
      render();
    };
  }
  render();
  byId('demo').hidden = false;
})();
