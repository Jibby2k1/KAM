(() => {
  const el = key => document.getElementById('offset-' + key)
  if (!el('e')) return
  function draw() {
    const n = Number(el('e').value)
    const g = (10 - n) / 10
    el('value').textContent = (100-n)+'% and '+n+'%'
    el('bar').setAttribute('x', 330 + Math.min(0, g*135))
    el('bar').setAttribute('width', Math.abs(g*135))
    el('bar').setAttribute('fill', g < 0 ? '#ba5027' : '#00796c')
    el('result').textContent = 'Both labels correct. Gradient = '+g.toFixed(2)+'. '+
      (g > 0 ? 'Same direction.' : g < 0 ? 'Direction reversed.' : 'The contributions cancel.')
  }
  el('e').addEventListener('input',draw)
  draw()
})()
