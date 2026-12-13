const fs=require('fs'),vm=require('vm'),assert=require('assert');
const html=fs.readFileSync('subtract-lab.html','utf8'),nodes={};
for(const [,id] of html.matchAll(/ id="(\w+)"/g))nodes[id]={setAttribute(a,b){this[a]=b}};
nodes.c.value=-25;nodes.w.value=10;
vm.runInNewContext(html.split('<script>')[1].split('</script>')[0],{document:{getElementById:id=>nodes[id]}});
for(let i=0;i<=100;i++)for(let j=-85;j<=0;j++){
 nodes.w.value=i;nodes.c.value=j;nodes.w.oninput();
 let p=(100*i+j*(100-i))/10000;
 assert(Math.abs(nodes.signed.cx-324-312*p)<1e-9);
 assert(Math.abs(nodes.bounded.cx-324-312*Math.max(0,p))<1e-9);
 assert(Math.abs(parseFloat(nodes.limit.textContent)+100*j/(100-j))<=.005001)
}
for(const [id,v] of [['normal',25],['zero',0],['negative',-12.5]]){
 nodes[id].onclick();assert.equal(parseFloat(nodes.result.textContent),v);
}
console.log('Checked 8686 settings and three boundary examples.')
