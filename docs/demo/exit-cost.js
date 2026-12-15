(() => {
  const get = key => document.getElementById('exit-' + key);
  const slider = get('count');
  function update() {
    const n = Number(slider.value);
    const loss = margin => Math.log1p(Math.exp(margin));
    get('label').textContent = 'With ' + n + ' previous ' + (n === 1 ? 'transition' : 'transitions') +
      ', the uncapped loss is ' + loss(n).toFixed(4) + ' nats for a letter and ' + loss(-n).toPrecision(3) + ' for a space.';
    get('cap').textContent = 'With the cap, the loss is ' + loss(1).toFixed(4) + ' nats for a letter and ' + loss(-1).toFixed(4) + ' for a space.';
    get('raw').style.width = (100 * loss(n) / 16.1) + '%';
    get('adjusted').style.width = (100 * loss(1) / 16.1) + '%';
  }
  slider.addEventListener('input', update);
  update();
})();
