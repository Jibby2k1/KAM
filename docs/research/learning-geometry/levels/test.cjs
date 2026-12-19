'use strict';
// Run with node test.cjs. Uses only local files and Node's standard library.
const assert = require('node:assert/strict');
const vm = require('node:vm');
const html = require('node:fs').readFileSync(require('node:path').join(__dirname,'../../../demo/levels.html'),'utf8');
assert.doesNotMatch(html,/\bsrc=|\burl\(|\bfetch\(|\bimport\(|@import|\/Users\/|\.kam-research|PC-\d/i);
const scripts=[...html.matchAll(/<script>([\s\S]*?)<\/script>/g)];
assert.equal(scripts.length,1);
assert.equal(html.split('<section id="outcomes">').length,2);
const stack=[];
for(const [full,close,name] of html.replace(scripts[0][0],'').matchAll(/<(\/?)([a-zA-Z]+)\b[^>]*>/g)){
  if(['meta','input','br'].includes(name)||full.endsWith('/>'))continue;
  if(close)assert.equal(stack.pop(),name,'closing '+name);
  else stack.push(name);
}
assert.deepEqual(stack,[]);
const elements={};
for(const [,id] of html.matchAll(/\bid="([^"]+)"/g)){
  assert(!Object.hasOwn(elements,id),'reused '+id);
  elements[id]={handlers:{},hidden:true,style:{},attrs:{},setAttribute(k,v){this.attrs[k]=v},
    addEventListener(k,v){this.handlers[k]=v}};
}
const links=[...html.matchAll(/\bhref="([^"]+)"/g)].map(m=>m[1]);
assert.deepEqual([...new Set(links.filter(s=>!s.startsWith('#')))].sort(),[
  'https://github.com/Jibby2k1/KAM/tree/main/docs/research/learning-geometry/levels',
  'index.html','training.html']);
for(const url of links)if(url.startsWith('#'))assert(elements[url.slice(1)],url);
for(const [,refs] of html.matchAll(/(?:\bfor|aria-labelledby|aria-describedby)="([^"]+)"/g))
  for(const id of refs.split(' '))assert(elements[id],id);
const env=vm.createContext({document:{getElementById:id=>elements[id],documentElement:{dataset:{}}}});
assert(!html.includes('@@'));
elements.shape.value='three';
elements.gap.value='1';
elements.amplitude.value='.5';
vm.runInContext(scripts[0][1],env,{timeout:1000});
for(const id of ['controls','presets','themebox','ent-presets','sign-controls'])assert.equal(elements[id].hidden,false);
function eq(x,y,t=1e-12){assert(Math.abs(Number(x)-y)<t,x+' vs '+y)}
const v=id=>Number.parseFloat(elements[id].textContent.replace('−','-'));
const points=d=>d.match(/[0-9.e+-]+/g).map(Number);
function defaults(){
 for(const [id,obj] of Object.entries(elements)){
   const tag=html.match(new RegExp('<[^>]* id="'+id+'"([^>]*)>([^<]*)'));
   if(obj.textContent!==undefined)assert.equal(obj.textContent,tag[2],id);
   for(const [key,val] of Object.entries(obj.attrs)){
     if(key==='aria-valuetext'||key==='class')continue;
     assert.equal(tag[1].match(new RegExp(' '+key+'="([^"]+)"'))[1],String(val),id+' '+key);
   }
 }
}
defaults();
const prob=z=>z.map(x=>Math.exp(x)/z.reduce((t,y)=>t+Math.exp(y),0));
const shannon=z=>Math.log(z.reduce((s,x)=>s+Math.exp(x),0))-prob(z).reduce((s,p,i)=>s+p*z[i],0);
function independently(z,a){
 const p=prob(z);
 const mu=z.reduce((s,x,i)=>s+p[i]*x,0);
 const h=z.map(x=>x>mu?x-mu:0);
 // Least-squares coefficient using pairwise covariance and variance.
 let num=0,den=0;
 p.forEach((pi,i)=>p.forEach((pj,j)=>{
   num+=pi*pj*(h[i]-h[j])*(z[i]-z[j])/2;
   den+=pi*pj*(z[i]-z[j])**2/2;
 }));
 const b=den>1e-20?num/den:0;
 const out=z.map((x,i)=>x+a*(h[i]-b*(x-mu)));
 const T=z[0]===z[2]?1:Math.log(p[2]/p[0])/Math.log(prob(out)[2]/prob(out)[0]);
 const tmp=z.map(x=>x/T);
 return {p,out,tmp,b,mu,T,den};
}
let states=0,samples=0;
for(const shape of ['low','high','three']){
 elements.shape.value=shape;elements.shape.handlers.change();
 for(let j=0;j<=40;j++){
  const d=(j/20)*Math.LN2;
  const z=shape==='three'?[0,d,2*d]:shape==='low'?[0,0,d]:[0,d,d];
  elements.gap.value=String(j/20);elements.gap.handlers.input();
  const base=independently(z,0);
  const {out:left}=independently(z,-1e-4),{out:right}=independently(z,1e-4);
  eq((shannon(right)-shannon(left))/2e-4,0,1e-8);
  const curve=points(elements['entropy-curve'].attrs.d);
  const scale=v('etop');
  assert.equal(curve.length,182);
  eq(scale,-v('ebottom'));
  for(let t=0;t<=90;t++){
   const amp=(t-45)/50;
   const delta=(shannon(independently(z,amp).out)-shannon(z))*1000;
   eq(curve[2*t],200+139*amp/.9,.00501);
   eq(curve[2*t+1],107-82*delta/scale,.000501);
   assert(curve[2*t+1]>=25&&curve[2*t+1]<=189);
   samples++;
  }
  for(let n=-18;n<=18;n++){
   const a=n/20;
   const test=env.levels(shape,d,a);
   const m=independently(z,a);
   eq(test.b,m.b);eq(test.variance,m.den);eq(test.t,m.T);eq(test.mu,m.mu);
   elements.amplitude.value=String(a);
   elements.amplitude.handlers.input();
   eq(v('amplitude-read'),a);eq(v('gap-read'),d,.000501);
   const rows=[z,m.out,m.tmp];
   rows.forEach((row,k)=>{
     eq(test.h[k],shannon(row));eq(v('h'+k),shannon(row),5.01e-8);
     let x=12;
     prob(row).forEach((pr,i)=>{
       eq(test.distributions[k][i],pr);eq(v('p'+k+i),pr*100,.00501);
       const attrs=elements['b'+k+i].attrs;
       eq(attrs.x,x);eq(attrs.width,pr*336);
       x+=pr*336;
       if(k===1&&i>0){
         assert.equal(Math.sign(row[i]-row[i-1]),Math.sign(z[i]-z[i-1]));
         const gap=z[i]-z[i-1];
         assert(Math.abs(row[i]-row[i-1]-gap)<=Math.abs(a)*gap+1e-13);
       }
     });
     eq(x,348);
   });
   const hxy=points(elements['hinge-line'].attrs.d);
   m.out.forEach((val,i)=>{
     eq(hxy[2*i],j?40+286*z[i]/z[2]:40);
     eq(hxy[2*i+1],j?193-154*(val-m.out[0])/(m.out[2]-m.out[0]):193);
   });
   eq(elements['temp-mid'].attrs.x+6,hxy[2]);eq(elements['hinge-mid'].attrs.cy,hxy[3]);
   eq(elements['temp-mid'].attrs.y+6,j?193-154*z[1]/z[2]:193);
   if(shape==='three'&&j&&a){
     assert(Math.abs(prob(m.tmp)[1]-prob(m.out)[1])>1e-8);
     assert.equal(Math.sign(prob(m.tmp)[1]-prob(m.out)[1]),Math.sign(a));
   }else{
     eq(m.T,1);prob(m.out).forEach((q,k)=>eq(q,base.p[k]));
   }
   eq(elements['entropy-dot'].attrs.cx,200+139*a/.9);
   eq(elements['entropy-dot'].attrs.cy,107-82000*(shannon(m.out)-shannon(z))/scale,1e-7);
   assert(!/NaN|undefined|Infinity/.test(elements.insight.textContent+elements['entropy-read'].textContent));
   states++;
  }
 }
}
const tiny=env.levels('low',1e-10,.5);
assert(tiny.variance>0&&tiny.variance<1e-20&&tiny.b===0);
assert(tiny.distributions[1][2]>tiny.distributions[0][2]);
for(const [key,shape,gap] of [['repeat','low',1],['wide','three',2],['regular-ent','three',1],['wide-ent','three',2],['two-ent','low',1],['reset','three',1]]){
 elements[key].handlers.click();assert.equal(elements.shape.value,shape);eq(elements.gap.value,gap);eq(elements.amplitude.value,.5);
 if(shape==='three')assert.equal(Math.sign(v('h1')-v('h0')),gap===1?-1:1);
}
elements.reverse.handlers.click();eq(v('amplitude-read'),-.5);
elements.reset.handlers.click();
eq(v('p10'),15.17);eq(v('p11'),26.86);eq(v('p12'),57.97);
eq(env.levels('three',Math.LN2,.5).t,91/88);
let a=-1,b=1;
for(const btn of ['flip-a','flip-b','flip-a','flip-b']){
 const result=env.pair(a,b);
 assert.equal(result.target,a*b);
 assert.equal(result.linear[0]-result.linear[1],2*b);
 assert.equal(result.spline[0]-result.spline[1],2*a*b);
 assert.equal(elements['first-ring'].attrs.cx,180+103*a);
 assert.equal(elements['first-ring'].attrs.cy,147-103*b);
 assert.equal(elements['partner-box'].attrs.y+25,147+103*b);
 assert(elements['spline-out'].textContent.endsWith('correct'));
 assert(elements['linear-out'].textContent.endsWith(a<0?'wrong':'correct'));
 elements[btn].handlers.click();
 if(btn==='flip-a')a*=-1;else b*=-1;
}
elements['sign-reset'].handlers.click();
defaults();
for(const theme of ['dark','light','']){
 elements.theme.value=theme;elements.theme.handlers.change();
 assert.equal(env.document.documentElement.dataset.theme,theme||undefined);
}
assert.equal(states,4551);assert.equal(samples,11193);
console.log('PASS. '+states+' score settings, '+samples+' entropy curve points, four sign pairs and both entropy directions.');
console.log('PASS. Independent pairwise slope, ranking, matched temperature, probabilities, entropy, zero derivative and tiny-variance exception.');
console.log('PASS. Diagram geometry, rounding, presets, reset, static fallback, accessibility references, theme, links, markup nesting and asset isolation.');
