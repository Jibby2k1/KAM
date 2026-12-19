'use strict';
// Run with node test.cjs from this directory. No packages, browser or network required.
const assert=require('node:assert/strict');
const fs=require('node:fs');
const vm=require('node:vm');
const page=fs.readFileSync(require('node:path').join(__dirname,'../../../demo/roles.html'),'utf8');
const scripts=Array.from(page.matchAll(/<script>([\s\S]*?)<\/script>/g));
assert.equal(scripts.length,1);
assert.doesNotMatch(page, /\bsrc=|\burl\(|\bfetch\(|\bimport\(|@import|\/Users\/|\.kam-research|PC-\d/i);
const elements={};
for(const [,id] of page.matchAll(/\bid="([^"]+)"/g)){
 assert(!Object.hasOwn(elements,id),id);
 elements[id]={style:{},handlers:{},attrs:{},hidden:true,
  setAttribute(k,v){this.attrs[k]=v},addEventListener(k,f){this.handlers[k]=f}};
}
const paths=[...page.matchAll(/\bhref="([^"]+)"/g)].map(m=>m[1]);
for(const url of ['width.html','index.html','https://github.com/Jibby2k1/KAM/tree/main/docs/research/learning-geometry/symmetry'])assert(paths.includes(url));
for(const url of paths)if(url.startsWith('#'))assert(elements[url.slice(1)]);
assert.match(page,/id="theta" type="range" min="0" max="3" step="0.05" value="1"/);
elements.theta.value='1';
const env=vm.createContext({document:{getElementById:id=>elements[id],documentElement:{dataset:{}}}});
vm.runInContext(scripts[0][1],env,{timeout:1000});
assert(!elements.controls.hidden && !elements.themebox.hidden);
const eq=(x,y)=>assert(Math.abs(x-y)<1e-12,x+' vs '+y);
const dot=(u,v)=>u[0]*v[0]+u[1]*v[1];
// Independent calculation from the two possible assignments for each of the three references.
function enumerate(theta,t){
 const u=[[.5,-.5],[.5,-.5],[.5,-.5],[-.5,.5]], h=[theta,0,0,theta];
 const similarity=(a,b)=>Math.exp(-t*u[a].reduce((s,v,j)=>s+(v-u[b][j])**2,0));
 let query=0,reference=0,entropy=0,crossing=0;
 const edit=[0,0];
 for(const [r,a,b] of [[1,2,3],[2,1,3],[3,1,2]]){
  const score=(a,b)=>Math.exp(h[0]*h[a]+h[r]*h[b]);
  const p=score(a,b)/(score(a,b)+score(b,a));
  if(r===1)crossing=1-p;
  const ratio=x=>.8+.1*(x*(similarity(0,a)+similarity(r,b))+(1-x)*(similarity(0,b)+similarity(r,a)));
  entropy+=(Math.log(ratio(p))-Math.log(ratio(.5)))/3;
  query+=(p-.5)*(dot(u[0],u[a])-dot(u[0],u[b]))/3;
  reference+=(p-.5)*(dot(u[r],u[b])-dot(u[r],u[a]))/3;
  for(const k of [0,1])edit[k]+=(p-.5)*(u[a][k]-u[b][k])/3;
 }
 const answer=Math.exp(edit[0])/(Math.exp(edit[0])+Math.exp(edit[1]));
 return {query,reference,answer,extra:Math.log(.5)-Math.log(answer),entropy,crossing};
}
let previous=1;
for(let j=0;j<=60;j++){
 const theta=j/20;
 const result=env.evaluateRoles(theta);
 for(const t of [0,.001,.2,1,5,100,1000]){
  const independent=enumerate(theta,t);
  for(const [key,val] of Object.entries(independent))eq(result[key],val);
 }
 assert(result.answer<previous);previous=result.answer;
 elements.theta.value=String(theta);
 elements.theta.handlers.input();
 assert.equal(elements.chance.textContent,(100*result.answer).toFixed(2)+'%');
 assert.equal(elements.pair.textContent,(100*result.crossing).toFixed(2)+'%');
 assert.equal(elements.loss.textContent,result.extra.toFixed(4));
 assert.equal(elements.entropy.textContent,'0.0000');
 assert.equal(elements.query.textContent,(j?'−':'')+Math.abs(result.query).toFixed(4));
 assert.equal(elements.ref.textContent,(j?'+':'')+result.reference.toFixed(4));
 assert.equal(elements.left.style.width,elements.right.style.width);
 assert(parseFloat(elements.left.style.width)<=50);
 eq(elements.cross.attrs['stroke-width']+elements.same.attrs['stroke-width'],10);
}
elements.reset.handlers.click();
for(const [key,value] of Object.entries({chance:'42.36%',pair:'73.11%',query:'−0.1540',ref:'+0.1540',loss:'0.1659',entropy:'0.0000',setting:'1.00'})){
 assert.equal(elements[key].textContent,value);
 assert(page.match(new RegExp('id="'+key+'"[^>]*>([^<]*)<'))[1]===value,'static '+key);
}
for(const theme of ['dark','light','']){
 elements.theme.value=theme;elements.theme.handlers.change();
 assert.equal(env.document.documentElement.dataset.theme,theme||undefined);
}
console.log('PASS. All 61 feature settings × 7 precisions × 3 reference choices, independently enumerated.');
console.log('PASS. Slider, labels, bars, pair widths, reset, themes, static worked values, navigation and asset isolation.');
