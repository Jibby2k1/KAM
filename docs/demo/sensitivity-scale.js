(() => {
  const el = s => document.getElementById('metric-' + s)
  if (!el('t')) return
  function draw() {
    const t = Number(el('t').value)/300
    const a = 1-.6*t, b = 1+.6*t
    el('value').textContent = (100*t).toFixed(1)+'%'
    el('ellipse').setAttribute('rx',104*Math.sqrt(a))
    el('ellipse').setAttribute('ry',104*Math.sqrt(b))
    const score = (i,u,v) => {
      const n = Math.sqrt(a*u*u+b*v*v), x = a*u/n, y = b*v/n
      const r = 2*((x+y)**2+y*y)/(a+2*b)
      for (const [key,val] of [['x',164+104*x],['y',160-104*y]]) {
        el('a'+i).setAttribute(key+'2',val)
        el('c'+i).setAttribute('c'+key,val)
      }
      el('bar'+i).setAttribute('width',140*r)
      el('n'+i).textContent = r.toFixed(4)+' × average response'
      return r
    }
    const r = score(1,3,2)-score(2,0,1)
    el('result').textContent = Math.abs(r)<1e-10 ? 'The two readers tie at one third.' :
       'Reader '+(r>0?'1':'2')+' has the stronger response. The model is unchanged.'
  }
  el('t').addEventListener('input',draw)
  draw()
})()
