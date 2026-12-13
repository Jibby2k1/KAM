const fs=require('fs'),assert=require('assert/strict'),items={}
const document={getElementById:id=>items[id]??={value:42}}
eval(fs.readFileSync('cutoff.html','utf8').split('<script>')[1].split('</script>')[0]+`
for(let x=30;x<=55;x++){
 el('slider').value=x
 const [g,m,f]=update()
 assert(Math.abs(g-Math.log(x/30))<1e-12)
 assert(x<=35?m===0&&f===0:m<0&&Math.abs(f-g/2)<1e-12)
}
`)
console.log('26 slider positions verified')
