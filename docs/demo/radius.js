(() => {
  const slider = document.getElementById('radius-size')
  if (!slider) return
  const art = document.getElementById('radius-view')
  function draw() {
    const c = Number(slider.value) / 100
    const r = Math.sqrt(Math.max(0, 1-c*c))
    const x = 250 + 105*r*r
    const dy = 105*c*r
    const teal = '#00776c', ink = '#18354c', orange = '#be581b'
    const circle = (x,y,r,color,fill='none') =>
      `<circle cx="${x}" cy="${y}" r="${r}" fill="${fill}" stroke="${color}" stroke-width="2.5"/>`
    const line = (x1,y1,x2,y2,color) =>
      `<path d="M ${x1} ${y1} L ${x2} ${y2}" stroke="${color}" stroke-width="1.8"/>`
    const label = (x,y,s) => `<text x="${x}" y="${y}" font-size="17" fill="${ink}">${s}</text>`
    let svg = line(75,160,535,160,'#c8cfd3') + line(250,30,250,290,'#c8cfd3')
    svg += circle(355,160,105*c,orange) + circle(355,160,3,orange,orange)
    svg += circle(250,160,3,ink,ink) + label(118,183,'Center') + label(383,183,'Start')
    if (c<=1) {
      svg += circle(250,160,105*r,teal)
      for (const y of [160-dy,160+dy]) {
        svg += line(355,160,x,y,ink) + circle(x,y,5,ink,ink)
      }
    }
    art.innerHTML = svg
    document.getElementById('radius-value').textContent = c.toFixed(2)
    document.getElementById('radius-note').textContent = c>1
      ? 'Impossible. The readable coordinate alone is longer than the desired final state.'
      : c===1 ? 'The controls coincide. Every other coordinate must become zero.'
      : c===0 ? 'The clue is already centered. All edits have length zero.'
      : 'Both controls move ' + c.toFixed(2) + ' units and end at radius 1. Their midpoint moves inward by ' + (c*c).toFixed(4) + '.'
  }
  slider.addEventListener('input',draw)
  draw()
})()
