(() => {
  const el = k => document.getElementById('mix-'+k)
  if(!el('n'))return
  const counts = {"xsum": [134174, 52989, 27945, 11325, 3063, 738, 124, 33, 9], "arxiv": [132207, 52757, 30630, 10490, 3152, 899, 205, 35, 18, 5, 2], "c4": [135318, 52435, 27423, 10587, 3009, 893, 325, 149, 72, 40, 27, 18, 13, 8, 8, 7, 7, 7, 7, 7, 6, 6, 4, 3, 3, 3, 3, 3, 2, 2, 2, 2, 1]}
  function draw(){
    const n = Number(el('n').value)
    const gain = Math.sqrt(1+2*n)
    const source = el('src').value
    const rows = counts[source]
    const total = rows.reduce((x,y)=>x+y,0)
    const support = rows.slice(n).reduce((x,y)=>x+y,0)
    el('count').textContent = String(n)
    el('summary').textContent = 'Maximum amplification '+gain.toFixed(2)+'×. '+support.toLocaleString('en-US')+' of '+total.toLocaleString('en-US')+' positions had at least this many consecutive mixes.'
    const svg = el('chart')
    const tag=(type,attrs,title)=>{
      const node=document.createElementNS('http://www.w3.org/2000/svg',type)
      for(const [k,v] of Object.entries(attrs))node.setAttribute(k,v)
      if(title)node.textContent=title
      svg.appendChild(node)
    }
    svg.replaceChildren()
    const label=(x,y,t)=>tag('text',{x,y,fill:'#142f45','font-size':15},t)
    const axis=y=>tag('path',{d:'M18 '+y+' H602',stroke:'#8098a8'})
    const width=584/(n+1)
    label(18,22,'Input errors along one path · total squared error = 1')
    axis(86)
    label(18,172,'Reconstruction errors · final magnitude '+gain.toFixed(2))
    axis(241)
    let e=0
    for(let j=0;j<=n;j++){
      const s=j===0?1:Math.SQRT2
      const d=(j%2?-1:1)*s/gain
      e=s*d-e
      for(const [v,y,h] of [[d,86,53],[e,241,55/gain]]){
        const w=Math.min(48,.78*width)
        tag('rect',{x:18+width*(j+.5)-w/2,y:y-Math.max(0,h*v),width:w,height:Math.abs(h*v),fill:v>0?'#147469':'#b55028',rx:2})
      }
    }
    if(Math.abs(Math.abs(e)-gain)>1e-10)throw Error('Invalid inverse')
  }
  el('n').addEventListener('input',draw)
  el('src').addEventListener('change',draw)
  draw()
})()
