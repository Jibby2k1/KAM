const assert=require('node:assert/strict'),fs=require('node:fs'),elems={}
const document={getElementById:id=>elems[id]??={style:{},value:1}}
const script=fs.readFileSync('rank-lab.html','utf8').split('<script>')[1].split('</script>')[0]
eval(script+`
let tail=Infinity,lead=0,minLoss=Infinity
for(let i=10;i<=400;i++){
 get('beta').value=i/100
 const [p,v,loss]=update()
 assert(p.every((x,j)=>x>0&&(!j||x<p[j-1])))
 assert(Math.abs(v.reduce((a,b)=>a+b)-loss)<1e-12)
 assert(v[1]<tail&&v[2]>lead&&loss<3.4)
 tail=v[1];lead=v[2];minLoss=Math.min(minLoss,loss)
}
for(const id of ['flat','reset','sharp','best'])get(id).onclick()
assert(update()[2]===minLoss)
console.log('391 settings and all presets passed. Minimum at',best)
`)
