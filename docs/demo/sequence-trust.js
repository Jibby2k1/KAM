(() => {
  const find = key => document.getElementById('trust-' + key);
  if (!find('lab')) return;
  const samples = {change:'RRRRSSSSSSSS', steady:'RRRRRRRRRRRR', alternate:'RSRSRSRSRSRS'};
  const percent = x => (100*x).toFixed(2) + '%';
  function render() {
    const series = samples[find('sample').value];
    const n = Number(find('step').value);
    let a = 1, b = 1, online = 1;
    const points = ['0,50'];
    for (let i = 0; i < n; ++i) {
      const p = series[i] === 'R' ? .8 : .2;
      online *= (a*p + b*(1-p))/(a+b);
      a *= p;
      b *= 1-p;
      points.push(((i+1)*30) + ',' + (100*b/(a+b)));
    }
    const weight = a/(a+b);
    const cost = Math.max(0,Math.log2(Math.max(a,b)/online));
    find('curve').setAttribute('points',points.join(' '));
    find('dot').setAttribute('cx',30*n);
    find('dot').setAttribute('cy',100*(1-weight));
    find('sequence').textContent = series.slice(0,n).padEnd(12,'·').split('').join(' ');
    find('count').textContent = n + ' of 12';
    find('stats').textContent = 'Weight on A ' + percent(weight) + ' · Weight on B ' + percent(1-weight)
      + ' · Next repeat ' + percent(.2+.6*weight);
    find('gap').textContent = 'Extra loss against the better fixed model so far is ' + cost.toFixed(4) + ' bits out of 1.';
    find('bar').style.width = (100*cost) + '%';
    find('next').disabled = n >= 12;
  }
  find('step').addEventListener('input',render);
  find('sample').addEventListener('change',() => {find('step').value = 0;render();});
  find('next').addEventListener('click',() => {find('step').value = Math.min(12,Number(find('step').value)+1);render();});
  find('reset').addEventListener('click',() => {find('step').value = 0;render();});
  render();
  find("lab").hidden = false;
})();
