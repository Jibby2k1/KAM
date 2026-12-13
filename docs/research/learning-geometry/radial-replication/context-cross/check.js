const fs=require('fs'),assert=require('assert/strict'),items={}
const document={getElementById:id=>items[id]??={value:11,checked:true}}
eval(fs.readFileSync('reach-lab.html','utf8').split('<script>')[1].split('</script>')[0]+`
for(let j=0;j<150;j++){
 for(const f of [true,false]){
  el('position').value=j;el('feature').checked=f
  const a=draw()
  assert(a.length<=9&&a[a.length-1]===j)
  if(!f)assert.equal(a.length,Math.min(j+1,5))
  if(f&&j>=12)assert.equal(a.length,6)
  if(f&&j===11)assert.equal(a[0],3)
  if(f){
   const used=new Set()
   for(let k=Math.max(0,j-4);k<=j;k++){
    used.add(k)
    function test(bits){
     let n=0
     while(n<Math.min(k,4)&&(bits&(1<<n)))n++
     return n>0&&2*n<=k
    }
    for(let b=0;b<16;b++)for(let l=0;l<4;l++)if(test(b)!==test(b^(1<<l)))used.add(k-l-1)
   }
   assert.deepEqual(a,[...used].sort((a,b)=>a-b))
  }
 }
}
`)
console.log('All 300 views checked, including exact flag dependencies by enumerating the 16 predecessor patterns.')
