(() => {
  const el = id => document.getElementById('step-cost-' + id);
  if (!el('slider')) return;
  // Starting probabilities for three tokens. The middle token was observed.
  const p = [.65, .25, .10], v = [2, 0, -2];
  function measure(t) {
    const mass = p.map((a,i) => a*Math.exp(-t*v[i]));
    const total = mass.reduce((x,y) => x+y);
    const q = mass.map(a => a/total);
    const slope = p.reduce((s,a,i) => s+a*v[i],0) - v[1];
    const kl = p.reduce((s,a,i) => s+a*Math.log(a/q[i]),0);
    return {q, benefit:t*slope, kl, saving:Math.log(q[1]/p[1])};
  }
  const x = t => 56+320*t, y = n => 226-76*n;
  for (const key of ['benefit','kl','saving']) {
    const pts = [];
    for (let j=0;j<=150;j++) {
      const t = j/100;
      pts.push(x(t)+','+y(measure(t)[key]));
    }
    el(key+'-line').setAttribute('points',pts.join(' '));
  }
  function update() {
    const t = Number(el('slider').value);
    const m = measure(t);
    const change = m.saving > 1e-8 ? "up from" : m.saving < -1e-8 ? "down from" : "unchanged from";
    el('value').textContent = t.toFixed(2);
    el('cursor').setAttribute('x1',x(t));
    el('cursor').setAttribute('x2',x(t));
    for (const key of ['benefit','kl','saving']) {
      el(key).textContent = m[key].toFixed(3);
      el(key+'-dot').setAttribute('cx',x(t));
      el(key+'-dot').setAttribute('cy',y(m[key]));
    }
    el("summary").textContent = "The observed token receives " + (100*m.q[1]).toFixed(1) + "% probability, " + change + " 25% initially.";
  }
  el('slider').addEventListener('input',update);
  update();
})();
