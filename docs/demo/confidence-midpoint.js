(() => {
  const el = id => document.getElementById('cm-' + id)
  const freq = el('freq'), mode = el('mode')
  function draw() {
    const clipped = mode.value === 'clip'
    const low = clipped ? .25 : .5
    const mid = clipped ? .5 : 1
    const loss = (x, p) => Math.log1p(Math.exp(x)) - p*x
    const gain = p => 1000*(Math.min(loss(low,p),loss(1.5,p))-loss(mid,p))
    const X = f => 78 + (f-45)*10.2
    const scale = clipped ? 0.49 : 1.16
    const Y = g => 103 - g*scale
    const f = Number(freq.value), g = gain(f/100)
    const dots = Array.from({length:551},(_,j)=>[X(45+j/10),Y(gain((450+j)/1000))])
    const line = (a,b,c,d,col,dash='') => '<line x1="'+a+'" y1="'+b+'" x2="'+c+'" y2="'+d+'" stroke="'+col+'" stroke-dasharray="'+dash+'"/>'
    const text = (x,y,s,anchor='middle') => '<text x="'+x+'" y="'+y+'" text-anchor="'+anchor+'" font-size="15" fill="currentColor">'+s+'</text>'
    const green = '#008477', red = '#cc5c32'
    let html = text(10,20,'Millinats saved per token vs the better reader','start')
    for (const y of (clipped ? [50,0,-50,-100,-150,-200,-250] : [25,0,-25,-50,-75,-100])) {
      html += text(65,Y(y)+5,y>0?'+'+y:y,'end')+line(78,Y(y),639,Y(y),'currentColor',y===0?'none':'2 8')
    }
    for (const x of [45,55,65,75,85,95,100]) html+=text(X(x),265,x+'%')
    html+=line(X(f),42,X(f),247,'currentColor','4 4')
    html+='<polyline points="'+dots.map(a=>a.join(',')).join(' ')+'" fill="none" stroke="#4779bd" stroke-width="3"/>'
    html+='<circle cx="'+X(f)+'" cy="'+Y(g)+'" r="6" stroke="white" stroke-width="1.5" fill="'+(g>=0?green:red)+'"/>'
    el('view').innerHTML=html
    el('label').textContent=f+'%'
    el('read').textContent='At '+f+'%, blending '+(g>=0?'saves ':'costs ')+Math.abs(g).toFixed(2)+' millinats per token compared with the better reader. The blend assigns '+(100/(1+Math.exp(-mid))).toFixed(1)+'% to the second token.'
  }
  freq.addEventListener('input',draw)
  mode.addEventListener('change',draw)
  draw()
})()
