const fs=require('fs'),vm=require('vm'),assert=require('assert');
const html=fs.readFileSync('width-transfer-lab.html','utf8'),nodes={};
for(const [,id] of html.matchAll(/ id="(\w+)"/g))nodes[id]={setAttribute(a,b){this[a]=b}};
nodes.spread.value=40;nodes.shared.value=0;nodes.delta.value=-10;
vm.runInNewContext(html.split('<script>')[1].split('</script>')[0],{document:{getElementById:id=>nodes[id]}});
for(let j=-30;j<=30;j++){
 let ref;
 for(let i=-50;i<=50;i++){
  nodes.shared.value=i;nodes.delta.value=j;
  const {p,q,kl,loss}=nodes.shared.oninput();
  ref=ref||q;
  assert(Math.abs(q.reduce((a,b)=>a+b)-1)<1e-12);
  assert(q.every((x,k)=>Math.abs(x-ref[k])<1e-12));
  assert(kl>=-1e-12 && kl<=j/10*Math.tanh(j/40)+1e-12);
  assert(loss<=Math.abs(j)/10+1e-12);
 }
}
nodes.common.onclick();assert.equal(nodes.loss.textContent,'0.0000');
nodes.one.onclick();assert.equal(nodes.range.textContent,'2.0000');
nodes.reset.onclick();assert.equal(nodes.kl.textContent,'0.0000');
console.log('6161 slider settings and three examples passed.')
for(let i=0;i<=80;i++){
 nodes.spread.value=i;nodes.spread.oninput();
 assert(Math.abs(+nodes.worst.textContent-i/10*Math.tanh(i/40))<.000051);
 assert(Math.abs(nodes.before.width+nodes.after.width-520)<1e-10);
}
console.log('All 81 binary settings attain the exact bound.')
