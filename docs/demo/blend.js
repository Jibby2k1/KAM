(() => {
  const el=k=>document.getElementById('blend-'+k)
  if (!el('weight')) return
  const sample=i=>{
    const w=i/100, a=.8-.7*w, b=.1+.5*w
    const ppl=1/Math.sqrt(a*b)
    return {a,b,ppl,x:120+3.6*i,y:225-68*(ppl-2.4)}
  }
  el('line').setAttribute('d',Array.from({length:101},(_,i)=>{
    const {x,y}=sample(i)
    return (i?'L':'M')+x+' '+y
  }).join(' '))
  function update(){
    const i=Number(el('weight').value)
    const {a,b,ppl,x,y}=sample(i)
    el('value').textContent=i+'%'
    el('a').textContent=(100*a).toFixed(1)+'%'
    el('b').textContent=(100*b).toFixed(1)+'%'
    el('p').setAttribute('width',360*a)
    el('q').setAttribute('width',360*b)
    el('dot').setAttribute('cx',x)
    el('dot').setAttribute('cy',y)
    el('ppl').textContent=ppl.toFixed(3)
    el('detail').textContent='Counts alone score 3.536 and the decoder alone scores 4.082. '+(ppl<sample(0).ppl-1e-10?'This combination beats both.':'This setting does not beat counts.')
  }
  el('weight').addEventListener('input',update)
  update()
})()
