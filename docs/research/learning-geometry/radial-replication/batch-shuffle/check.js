const fs=require('fs'),assert=require('assert/strict'),items={}
const document={getElementById:id=>items[id]??={value:({step:6,start:1,order:0,panel:'grants',metric:'cal'})[id]}}
eval(fs.readFileSync('shuffle-lab.html','utf8').split('<script>')[1].split('</script>')[0]+`
for(const panel of ['grants','meetings'])for(const metric of ['cal','logrank'])for(let j=0;j<7;j++){
 el('panel').value=panel;el('metric').value=metric;el('step').value=j
 const res=draw()
 for(const [i,key] of ['E','L'].entries()){
  const a=data.filter(r=>r[0]===panel&&r[1]===metric&&r[2]===key&&r[3]===steps[j])
  assert.equal(a.length,24)
  assert(Math.abs(res[i]-Math.hypot(...a.map(r=>r[6]-r[7]))/Math.sqrt(24))<1e-10)
  if(j<=(i?3:2))assert.equal(res[i],0)
 }
 for(let s=1;s<=6;s++)for(let o=0;o<4;o++){
  selectCell(s,o)
  assert.equal((el('plot').innerHTML.match(/<g role=/g)||[]).length,48)
  assert.equal((el('plot').innerHTML.match(/circle r="10"/g)||[]).length,2)
  assert(!/NaN|undefined|Infinity/.test(el('values').innerHTML+el('plot').innerHTML))
 }
}
`)
console.log('Verified 672 interactive selections across 28 views, paired RMS values and shared histories.')
