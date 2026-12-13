const fs=require('fs'),vm=require('vm'),assert=require('assert');
const html=fs.readFileSync('jacobian-lab.html','utf8'),nodes={};
for(const [,id] of html.matchAll(/ id="(\w+)"/g))nodes[id]={setAttribute(a,b){this[a]=b}};
nodes.mode.value=-1;nodes.eta.value=25;
vm.runInNewContext(html.split('<script>')[1].split('</script>')[0],{document:{getElementById:id=>nodes[id]}});
for(let a of [-1,1])for(let i=0;i<=50;i++){
 nodes.mode.value=a;nodes.eta.value=i;nodes.eta.oninput();
 for(let [id,k,label] of [['good',1,'ok'],['bad',-1,'wrong']]){
  let loss=(1-k*i/50)**2;
  assert.equal(nodes[label].textContent.split('loss ')[1],loss.toFixed(4));
  assert(Math.abs(nodes[id].cy-258+48*loss)<1e-9);
  assert(Math.abs(nodes[id].cx-335-237.5*k*a*i/50)<1e-9);
 }
}
console.log('Checked both loss curves and 102 step settings.')
