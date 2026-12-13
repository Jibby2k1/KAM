const fs=require('fs'),vm=require('vm'),assert=require('assert');
const html=fs.readFileSync('signed-lab.html','utf8'),nodes={};
for(const [,id] of html.matchAll(/ id="(\w+)"/g))nodes[id]={setAttribute(a,b){this[a]=b}};
nodes.s.value=0;nodes.t.value=55;
vm.runInNewContext(html.split('<script>')[1].split('</script>')[0],{document:{getElementById:id=>nodes[id]}});
for(let i=-90;i<=90;i++){
 nodes.t.value=i;
 nodes.reset.onclick();
 assert.equal(nodes.point.cx,320);
 assert.equal(Number(nodes.grad.textContent),-i/100);
 let before=Number(nodes.loss.textContent);
 nodes.step.onclick();
 assert(Number(nodes.loss.textContent)<=before);
 for(let j=-200;j<=200;j+=5){
  nodes.s.value=j;nodes.s.oninput();
  const f=x=>(Math.tanh(x)-i/100)**2/2;
  assert(Math.abs((f(j/100+1e-5)-f(j/100-1e-5))/2e-5-Number(nodes.grad.textContent))<.000051);
 }
}
console.log('181 initial steps and 14661 finite differences verified')
