(() => {
  const get = id => document.getElementById('rank-' + id);
  const root = get('lab');
  if (!root) return;
  const x = [-1, 0, 1];
  const weights = [.25, .5, .25];
  function update() {
    const strength = Number(get('strength').value);
    const confidence = Number(get('confidence').value);
    get('v').textContent = strength.toFixed(1);
    get('t').textContent = confidence.toFixed(2) + '×';
    const product = x.map(() => strength / (8 * (1 + strength)));
    const temperature = x.map(v => {
      const z = 11 + 30 * v;
      return confidence * .7 * Math.log(3) * (2*v-1) * (1 + z / (2*(1+Math.abs(z)))) * (2*v*v-1);
    });
    function display(prefix, margins) {
      const cost = margins.reduce((sum, m, i) => {
        const p = 1 / (1 + Math.exp(-m));
        get(prefix + i).textContent = (p*100).toFixed(1) + '%';
        return sum + weights[i] * Math.log1p(Math.exp(-m));
      }, 0);
      get(prefix + 'loss').textContent = cost.toFixed(4);
      return cost;
    }
    const delta = display('p', product) - display('c', temperature);
    get('message').textContent = Math.abs(delta)<.0001 ? 'Nearly equal loss.' :
      (delta>0 ? 'Temperature' : 'Product') + ' has lower loss by ' + Math.abs(delta).toFixed(4) + ' nats.';
  }
  for (const id of ['strength', 'confidence']) get(id).addEventListener('input',update);
  get('reset').addEventListener('click', () => {
    get('strength').value = 1;
    get('confidence').value = 1;
    update();
  });
  update();
  root.hidden = false;
})();
