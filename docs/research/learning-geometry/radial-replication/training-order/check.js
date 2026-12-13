const fs=require('fs'),assert=require('assert/strict'),items={}
const document={getElementById:id=>items[id]??={value:id==='step'?6:'cal',
stepDown(){this.value--},stepUp(){this.value++}}}
eval(fs.readFileSync('order-lab.html','utf8').split('<script>')[1].split('</script>')[0]+`
for(const metric of ['cal','logrank']){
 el('metric').value=metric
 for(let j=6;j>=0;j--){
  update()
  assert.equal(el('step').value,j)
  assert.equal(el('back').disabled,j===0)
  assert.equal(el('forward').disabled,j===6)
  const text=el('tables').innerHTML
  assert.equal((text.match(/<td /g)||[]).length,48)
  assert(!/NaN|undefined|Infinity/.test(text))
  const results=data['grants_'+metric][j].flat().map((x,k)=>x>0&&data['meetings_'+metric][j].flat()[k]>0).filter(Boolean).length
  assert(el('summary').textContent.includes('in '+results+' of 24'))
  if(j)el('back').onclick()
 }
 for(let j=0;j<6;j++)el('forward').onclick()
}
`)
console.log('Verified both metrics, seven steps, 48 cells per view and navigation.')
