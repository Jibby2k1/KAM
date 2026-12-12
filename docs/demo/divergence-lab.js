(() => {
  const root = document.getElementById('divergence-lab');
  if (!root) return;
  const get = id => root.querySelector('#kl-' + id);
  const p = [0.5, 0.3, 0.2];
  const divergence = q => p.reduce((s, x, i) => s + x * Math.log(x / q[i]), 0);
  const xy = q => [180 + 150 * (q[2] - q[1]), 290 - 260 * q[0]];
  function forecast(degrees) {
    const a = degrees * Math.PI / 180;
    const v = [Math.cos(a), Math.cos(a + 2*Math.PI/3), Math.cos(a - 2*Math.PI/3)];
    const at = t => p.map((x,i) => x + t*v[i]);
    let lo = 0, hi = Math.min(...p.map((x,i) => v[i] < 0 ? -x/v[i] : Infinity));
    for (let i = 0; i < 52; ++i) {
      const mid = (lo+hi)/2;
      if (divergence(at(mid)) < 0.09) lo = mid;
      else hi = mid;
    }
    return at(lo);
  }
  const curve = Array.from({length:360}, (_,i) => xy(forecast(i)).join(','));
  get('loop').setAttribute('points',curve.join(' '));
  function draw() {
    const angle = Number(get('angle').value);
    const q = forecast(angle);
    const [x,y] = xy(q);
    const change = Math.log(p[0]/q[0]);
    get('point').setAttribute('cx',x);
    get('point').setAttribute('cy',y);
    get('line').setAttribute('x2',x);
    get('line').setAttribute('y2',y);
    get('degrees').textContent = angle + '°';
    get('probabilities').textContent = q.map((a,i) => 'ABC'[i]+' '+(100*a).toFixed(1)+'%').join('   ·   ');
    get('distance').textContent = divergence(q).toFixed(3)+' nats';
    get('loss').textContent = (change > 0.0005 ? '+' : '') + (Math.abs(change)<0.0005?0:change).toFixed(3)+' nats';
    get('note').textContent = Math.abs(change)<0.0005 ? 'The probability of A stays fixed. Only B and C trade probability.' :
      change < 0 ? 'A became more likely, so the model loses less when A occurs.' :
      'A became less likely, so the model loses more when A occurs.';
  }
  get('angle').addEventListener('input',draw);
  get('flip').addEventListener('click',() => {
    get('angle').value = (Number(get('angle').value)+180)%360;
    draw();
  });
  draw();
  root.hidden = false;
})();
