const fs=require('fs'),vm=require('vm'),assert=require('assert');
const html=fs.readFileSync('token-gain.html','utf8'),nodes={};
for(const [,id] of html.matchAll(/ id="(\w+)"/g))nodes[id]={setAttribute(a,b){this[a]=b}};
nodes.b.value=50;nodes.t.value=150;
const env={document:{getElementById:id=>nodes[id]}};
vm.runInNewContext(html.split('<script>')[1].split('</script>')[0],env);
for(let j=0;j<=100;j++){
 nodes.b.value=j;
 let max=-Infinity;
 for(let i=0;i<=300;i++){
  const r=env.values(i/100,j/100);
  const z=[-i/100,i*j/10000,i/100].map(v=>Math.exp(v));
  const q=z.map(v=>v/z.reduce((a,b)=>a+b));
  assert(Math.abs(r.gain-Math.log(q[1]*3))<1e-12);
  assert(Math.abs(r.kl+q.reduce((s,v)=>s+Math.log(v*3)/3,0))<1e-12);
  assert(Math.abs(r.gain-r.shift+r.kl)<1e-12 && r.kl<=i*i/20000+1e-12);
  max=Math.max(max,r.gain);
 }
 assert(Math.abs(nodes.best.onclick().gain-max)<1e-12);
 assert(!nodes.curve.d.includes('NaN'));
}
assert(nodes.small.onclick().gain>0);assert(nodes.large.onclick().gain<0);
nodes.best.onclick();assert(nodes.t.value===55);
console.log('Verified all 30,401 settings, 101 optima and the small and overshoot examples.');
