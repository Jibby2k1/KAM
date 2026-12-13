const fs=require('fs'),vm=require('vm'),assert=require('assert');
const html=fs.readFileSync('mass-lab.html','utf8'),nodes={};
for(const [,id] of html.matchAll(/ id="(\w+)"/g))nodes[id]={setAttribute(a,b){this[a]=b}};
nodes.p.value=70;nodes.d.value=80;
vm.runInNewContext(html.split('<script>')[1].split('</script>')[0],{document:{getElementById:id=>nodes[id]}});
for(let p=0;p<=100;p++)for(let d=0;d<=100;d++){
 nodes.p.value=p;nodes.d.value=d;nodes.p.oninput();
 for(const a of ['cx','cy']){
  const x=a==='cx'?105:175;
  assert(Math.abs(nodes.out[a]-x-(nodes.far[a]-x)*p/100)<1e-9);
 }
 assert(Math.abs(Number(nodes.amount.textContent.split(' = ')[1])-p*d/1000)<1e-9)
}
nodes.same.onclick();assert.equal(nodes.out.cx,105);
nodes.apart.onclick();assert.equal(nodes.out.cx,195);
console.log('Verified 10,201 weight and distance combinations and both examples.');
