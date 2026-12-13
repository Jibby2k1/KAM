const fs=require('fs'),assert=require('assert/strict'),items={}
const document={getElementById:id=>items[id]??={value:id==='signal'?60:2,setAttribute(k,v){this[k]=v}}}
eval(fs.readFileSync('projection-lab.html','utf8').split('<script>')[1].split('</script>')[0]+`
for(let z=5;z<=90;z++){
 el('signal').value=z
 const results=[0,1,2].map(i=>{el('truth').value=i;return update()})
 for(const a of results){
  assert(a.t>0&&a.t<1&&a.y>=32&&a.y<274&&a.x>70&&a.x<490,JSON.stringify(a))
  assert.equal(a.dist,results[0].dist)
  assert(Math.abs(a.p.reduce((s,v)=>s+v,0)-1)<1e-12)
  assert(Math.abs((a.p[0]-a.q[0])/.36-(a.p[1]-a.q[1])/.44)<1e-12)
 }
 if(z!==20)assert(results.some(a=>a.gain>0)&&results.some(a=>a.gain<0))
}
`)
console.log('258 probability settings verified.')
