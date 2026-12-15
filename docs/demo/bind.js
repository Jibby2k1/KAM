(() => {
  const find = k => document.getElementById('bind-'+k)
  const a = find('a'), b = find('b')
  function show(){
    const x = +a.value/100, y = +b.value/100
    const left = Math.abs(x+y), right = Math.abs(x-y), gap=left-right
    const side = Math.abs(gap)<1e-10 ? 'Tie' : gap>0?'Same sign':'Opposite signs'
    find('text').textContent = 'x = '+x.toFixed(2)+'    y = '+y.toFixed(2)+'    •    '+side
    find('plus').value = left
    find('minus').value = right
    find('values').textContent = left.toFixed(2)+' − '+right.toFixed(2)+' = '+gap.toFixed(2)
  }
  for(const slider of [a,b]) slider.addEventListener('input',show)
  show()
})()
