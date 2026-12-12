const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const elm={};
const root={querySelector(s){return elm[s]??=( {value:30,setAttribute(k,v){this[k]=v},addEventListener(k,cb){this[k]=cb}} )}};
vm.runInNewContext(fs.readFileSync(process.argv[2],'utf8'),{document:{getElementById:()=>root}});
const get = key=>elm['#kl-'+key];
assert.equal(root.hidden,false);
for(let i=0;i<360;i++){
 get('angle').value=i;get('angle').input();
 const point=get('point'),a=(290-point.cy)/260,c=((point.cx-180)/150+1-a)/2;
 const q=[a,1-a-c,c];
 const kl=[.5,.3,.2].reduce((s,p,i)=>s+p*Math.log(p/q[i]),0);
 assert.ok(q.every(x=>x>0));
 assert.ok(Math.abs(kl-.09)<1e-12);
 const loss=parseFloat(get('loss').textContent);
 assert.ok(Math.abs(loss-Math.log(.5/a))<.00051);
 get('flip').click();
 assert.equal(get('angle').value,(i+180)%360);
 assert.ok(loss*parseFloat(get('loss').textContent)<=0);
}
console.log('360 directions and reversals checked using recovered probabilities.');
