const assert=require('node:assert/strict'),fs=require('node:fs'),elems={};
const document={getElementById:id=>elems[id]??={value:100,setAttribute(){}}};
const code=fs.readFileSync('sphere.html','utf8').split('<script>')[1].split('</script>')[0];
eval(code+`
for(let i=20;i<=155;i++){
 el('radius').value=i;const [p,q]=draw();
 for(let j=0;j<3;j++)assert(Math.abs(Math.log(q[3]/q[j])-Math.log(p[3]/p[j])-(1-(i/100)**2)/2)<1e-12);
 if(i===100)p.forEach((a,j)=>assert(Math.abs(a-q[j])<1e-12));
}
console.log('All 136 distances and 408 odds ratios passed.');
`)
