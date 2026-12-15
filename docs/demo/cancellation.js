(() => {
  const get = id => document.getElementById('cancel-' + id)
  const slider = get('angle')
  // Measured RMS of the count, size and sum edits on the 15,000 positions.
  const a = .00999321839544907 ** 2, b = .009994042343202406 ** 2
  const cross = .00005418055967257232 ** 2 - (a + b) / 2
  function draw() {
    const angle = Number(slider.value)
    const x = Math.cos(angle * Math.PI / 180), y = Math.sin(angle * Math.PI / 180)
    const rms = Math.sqrt(a*x*x + b*y*y + 2*cross*x*y)
    get('output').textContent = angle + '°'
    get('response').value = rms
    get('read').textContent = 'Count weight ' + (.01*x).toFixed(5) + ' · Size weight ' +
      (.01*y).toFixed(5) + ' · RMS change ' + rms.toFixed(7)
  }
  slider.addEventListener('input', draw)
  draw()
})()
