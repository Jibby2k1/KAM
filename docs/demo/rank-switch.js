(() => {
  const el = id => document.getElementById('rs-' + id)
  const slider = el('slide')
  function render() {
    const b = Number(slider.value) / 100
    const c = 0.4 / (1 + 2043 * (1 / 18387) ** b)
    const values = [0.31, 0.29, c, 0.4 - c]
    const names = ['Seen A', 'Seen B', 'New C', 'Other new (sum)']
    const winner = c > 0.31 ? 2 : 0
    const pct = v => (100*v).toFixed(2) + '%'
    el('factor').textContent = b.toFixed(2)
    slider.setAttribute('aria-valuetext', b.toFixed(2))
    el('chart').innerHTML = values.map((v,i) => {
      const y = 20 + 47*i
      const fill = i < 2 ? '#3263a2' : '#008071'
      return '<g transform="translate(0 '+y+')"><text x="4" y="21" fill="currentColor" font-size="16">'+names[i]+'</text>' +
        '<rect x="148" width="350" height="28" rx="4" fill="currentColor" opacity=".08"/>' +
        '<rect x="148" width="'+875*v+'" height="28" rx="4" fill="'+fill+'"/>' +
        '<text x="511" y="21" fill="currentColor" font-size="16">'+pct(v)+(winner===i?' ★':'')+'</text></g>'
    }).join('') + '<text x="148" y="217" fill="currentColor" font-size="15">0%</text><text x="498" y="217" text-anchor="end" fill="currentColor" font-size="15">40%</text>'
    el('result').textContent = names[winner] + ' leads at ' + pct(values[winner]) + '. Seen tokens still total 60% and new tokens still total 40%.'
  }
  slider.addEventListener('input', render)
  el('reset').addEventListener('click', () => { slider.value = '100'; render() })
  render()
})()
