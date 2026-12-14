(() => {
  const series = {"dotH": [[0.35, 8.963586280956726], [0.45, 7.869988028065045], [0.55, 5.17182686435369], [0.65, 1.0034266739991082], [0.75, -4.359422674925284], [0.85, -10.586408361664468], [0.95, -17.390834460841553], [1.0, -20.942480535850905], [1.05, -24.567362020910366], [1.15, -31.978171118923093]], "dotS": [[0.35, 9.144172624541369], [0.45, 7.935381861904567], [0.55, 5.063700734159404], [0.65, 0.6733333243733597], [0.75, -4.9547021176081785], [0.85, -11.479958705407078], [0.95, -18.601647216147654], [1.0, -22.31532962560756], [1.05, -26.103163257429784], [1.15, -33.839968501189865]], "radialH": [[0.35, 7.853385793944234], [0.45, 6.620739619903837], [0.55, 3.883116832338551], [0.65, -0.2325575865143037], [0.75, -5.468689037765095], [0.85, -11.51064496248111], [0.95, -18.08366836353148], [1.0, -21.505536296688277], [1.05, -24.993022923306185], [1.15, -32.11150230568993]], "radialS": [[0.35, 8.019452688364126], [0.45, 6.649514328556094], [0.55, 3.7125506351260995], [0.65, -0.6518546447802365], [0.75, -6.178318449928], [0.85, -12.541784230029052], [0.95, -19.455071934706858], [1.0, -23.05083132700325], [1.05, -26.713410608446786], [1.15, -34.18283724709692]]}
  const el = key => document.getElementById('sc-' + key)
  const limit = Math.ceil(Math.max(...Object.values(series).flat().map(p => Math.abs(p[1]))) / 5) * 5
  const X = b => 68 + 530 * (b - .35) / .8
  const Y = v => 122 - 82 * v / limit
  function draw() {
    const points = series[el('query').value + el('label').value]
    const [beta, loss] = points[Number(el('index').value)]
    el('beta').textContent = beta.toFixed(2)
    el('index').setAttribute('aria-valuetext', beta.toFixed(2))
    let html = '<g fill="currentColor" font-size="16"><text x="68" y="19">History minus baseline · millinats per target</text>'
    for (const y of [-limit, 0, limit]) {
      html += `<text x="56" y="${Y(y)+5}" text-anchor="end">${y}</text><path d="M68 ${Y(y)}H598" stroke="currentColor" opacity="${y===0?.67:.18}"/>`
    }
    for (const b of [.35,.55,.75,1,1.15]) html += `<text x="${X(b)}" y="231" text-anchor="middle">${b.toFixed(2)}</text>`
    html += '<text x="330" y="257" text-anchor="middle">Inverse temperature</text></g>'
    html += `<polyline fill="none" stroke="currentColor" stroke-width="2" points="${points.map(([b,v]) => X(b)+','+Y(v)).join(' ')}"/>`
    for (const [b,v] of points) html += `<circle cx="${X(b)}" cy="${Y(v)}" r="5" fill="${v<0?'#169783':'#db7441'}"/>`
    el('lines').innerHTML = html + `<circle cx="${X(beta)}" cy="${Y(loss)}" r="10" fill="none" stroke="currentColor" stroke-width="2"/>`
    el('value').textContent = 'At ' + beta.toFixed(2) + ', history training ' + (loss < 0 ? 'saves ' : 'costs ') + Math.abs(loss).toFixed(2) + ' millinats per prediction on average.'
  }
  for (const key of ['query','label','index']) el(key).addEventListener('input',draw)
  draw()
})()
