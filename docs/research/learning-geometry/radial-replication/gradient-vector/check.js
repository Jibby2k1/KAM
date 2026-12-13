const assert=require('node:assert/strict'),fs=require('node:fs'),elems={}
const document={getElementById:id=>elems[id]??={value:id==='shift'?-2:1,setAttribute(k,v){this[k]=v}}}
const code=fs.readFileSync('key-turn.html','utf8').split('<script>')[1].split('</script>')[0]
eval(code+`
for(let i=-70;i<=30;i++)for(let j=0;j<=40;j++){
 get('shift').value=i/20
 get('height').value=j/20
 update()
 const a=1+i/20,b=j/20
 const c=(a+b*b)/(Math.hypot(a,b)*Math.hypot(1,b))
 const want=Math.acos(Math.min(1,Math.max(-1,c)))*180/Math.PI
 const label=get('read').textContent.split('Turn ')[1]
 if(a===0&&b===0)assert.equal(label,'undefined')
 else assert(Math.abs(parseFloat(label)-want)<.051)
 assert(!JSON.stringify(elems).match(/NaN|Infinity/))
}
for(const [id,end] of [['zero','undefined'],['turn','90.0°'],['stretch','0.0°']]){
 get(id).onclick()
 assert(get('read').textContent.endsWith(end))
}
console.log('4141 vectors and three presets passed')
`)
