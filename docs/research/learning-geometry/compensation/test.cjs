// Node standard library only. Run node test.cjs [path/to/compensation.html].
'use strict';
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path'),vm=require('node:vm');
const page=fs.readFileSync(process.argv[2]||path.join(__dirname,'compensation.html'),'utf8');
assert.doesNotMatch(page,/@@|\bsrc=|\bfetch\(|@import|url\(/i);
const scripts=Array.from(page.matchAll(/<script>([\s\S]*?)<\/script>/g));
assert.equal(scripts.length,1);
const clean=page.replace(scripts[0][0],'');
const stack=[];
for(const [s,close,tag] of clean.matchAll(/<(\/?)([A-Za-z]+)\b[^>]*>/g)){
 if(['input','meta','br'].includes(tag)||s.endsWith('/>'))continue;
 if(close)assert.equal(stack.pop(),tag,s);
 else stack.push(tag);
}
assert.deepEqual(stack,[]);
const e={};
for(const [tag,id] of clean.matchAll(/<[^>]+? id="([^"]+)"[^>]*>/g)){
 assert(!Object.hasOwn(e,id),'Duplicate '+id);
 e[id]={tag,value:(tag.match(/value="([^"]+)"/)||['',''])[1],attrs:{},handlers:{},hidden:tag.includes('hidden'),
  setAttribute(k,v){this.attrs[k]=v},addEventListener(k,f){this.handlers[k]=f}};
}
const urls=new Set();
for(const [,href] of clean.matchAll(/\bhref="([^"]+)"/g)){
 if(href.startsWith('#'))assert(e[href.slice(1)],href);
 else urls.add(href);
}
assert.deepEqual([...urls].sort(),['https://github.com/Jibby2k1/KAM/tree/main/docs/research/learning-geometry/compensation','index.html','votes.html']);
for(const [,refs] of clean.matchAll(/(?:aria-labelledby|aria-describedby|\bfor)="([^"]+)"/g))
 for(const id of refs.split(' '))assert(e[id],id);
const document={getElementById:id=>e[id],documentElement:{dataset:{}}};
const box={document};
vm.runInNewContext(scripts[0][1],box,{timeout:2000});
for(const id of ['controls','modes','themebox'])assert(!e[id].hidden);
function staticDefault(){
 for(const [id,c] of Object.entries(e)){
  if(c.textContent!==undefined)assert(clean.includes(c.tag+c.textContent+'<'),id);
  for(const [k,v] of Object.entries(c.attrs))assert(c.tag.includes(' '+k+'="'+v+'"'),id+' '+k);
 }
}
staticDefault();
function set(id,x,event='input'){e[id].value=String(x);e[id].handlers[event]()}
function click(id){e[id].handlers.click()}
function near(x,y,eps=1e-10){assert(Number.isFinite(x)&&Math.abs(x-y)<=eps,x+' vs '+y+' tol '+eps)}
const num=id=>parseFloat(e[id].textContent);
const pair=s=>s.match(/-?\d+(?:\.\d+)?/g).map(Number);
const mix=(p,v)=>(17*p+3*v)/20;
function verifyOpt(q,v,t,p){
 assert(0<=p&&p<=1);
 if(t===0){near(p,Math.max(0,Math.min(1,(20*q-3*v)/17)));return}
 if(t===1){near(p,q);return}
 const r=mix(p,v);
 assert(p>0&&p<1);
 // Zero of the derivative after clearing all denominators, strict convexity in the interior.
 near(t*20*(p-q)*r*(1-r)+(1-t)*17*(r-q)*p*(1-p),0,1e-11);
}
function readout(id,p,q){
 near(num(id+'-value'),p*100,.005001);
 near(parseFloat(e[id+'-bar'].attrs.style.slice(6)),p*100,1e-7);
 assert.equal(e[id+'-choice'].textContent,Math.abs(p-.5)<1e-10?'Tie':(p>.5?'Favors A':'Favors B'));
 if(id==='truth')return;
 const label=e[id+'-cost'].textContent;
 if(p===0||p===1)assert.equal(label,'Infinite extra loss');
 else if(Math.abs(p-q)<1e-10)assert.equal(label,'Zero extra loss');
 else{
  const loss=q*(Math.log(q)-Math.log(p))+(1-q)*(Math.log1p(-q)-Math.log1p(-p));
  if(loss<.00005)assert.equal(label,'Under 0.0001 extra nats');
  else near(parseFloat(label),loss,.00005001);
 }
}
let tested=0,paths=0,thresholds=0;
for(const Q of [5,10,15,20,44,47,49,50,51,53,55,56,69,80,85,90,95]){
 for(const V of new Set([0,1,5,10,20,33,50,67,80,90,95,99,100,Q])){
  const q=Q/100,v=V/100;
  set('truth',Q);set('bank',V);
  for(const T of [0,1,25,30,31,50,75,99,100]){
   const t=T/100;
   set('restore',T);
   const p=box.best(q,v,t),r=mix(p,v);
   verifyOpt(q,v,t,p);
   for(const [id,x] of [['truth',q],['reader',p],['mixed',r]])readout(id,x,q);
   const bottom=num('tick0'),top=num('tick4');
   assert(bottom>=0&&top<=100&&top>bottom);
   for(let k=1;k<=3;k++)near(num('tick'+k),bottom+(top-bottom)*k/4);
   const x=w=>50+286*w,y=w=>204-182*(100*w-bottom)/(top-bottom);
   near(+e.reader.attrs.cx,x(t),.00051);near(+e.reader.attrs.cy,y(p),.00051);
   const xy=pair(e.mixed.attrs.d);
   near(xy[0],x(t),.00051);near(xy[1],y(r),.00051);
   near(pair(e.cursor.attrs.d)[0],x(t),.00051);
   near(pair(e['truth-line'].attrs.d)[1],y(q),.00051);
   if(T===0){
    const a=pair(e['reader-path'].attrs.d),b=pair(e['mix-path'].attrs.d);
    assert.equal(a.length,202);assert.equal(b.length,202);
    let last=p;
    for(let k=0;k<=100;k++){
     const w=k/100,u=box.best(q,v,w),s=mix(u,v);
     verifyOpt(q,v,w,u);
     assert((u-last)*(q-p)>=-1e-13);last=u;
     for(const [track,value] of [[a,u],[b,s]]){
      near(track[2*k],x(w),.00051);
      near(track[2*k+1],y(value),.00051);
      assert(track[2*k+1]>=22&&track[2*k+1]<=204);
     }
     paths++;
    }
    for(const combined of [false,true]){
     const tie=box.tie(q,v,combined);
     const L=combined?r:p,R=combined?mix(q,v):q;
     if(tie===null)assert((L-.5)*(R-.5)>0||Math.abs(L-R)<1e-11);
     else{
      const u=box.best(q,v,tie);
      assert(tie>=0&&tie<=1);
      near(combined?mix(u,v):u,.5);
      thresholds++;
     }
    }
   }
   tested++;
  }
 }
}
near(box.tie(.55,1,false),10/33);
click('reset');near(num('reader-value'),47.06);
set('restore',30);assert.equal(e['reader-choice'].textContent,'Favors B');
set('restore',31);assert.equal(e['reader-choice'].textContent,'Favors A');
click('half');near(num('reader-value'),51.61);
click('reset');click('reverse');near(num('reader-value'),64.71);
click('match');near(num('reader-value'),55);near(num('mixed-value'),55);
click('floor');near(num('reader-value'),0);near(num('mixed-value'),15);
for(const [id,rho,want] of [['low',0,78.99],['same',.15,80],['high',.30,81.13]]){
 click(id);
 for(const k of ['low','same','high'])assert.equal(e[k].attrs['aria-pressed'],String(id===k));
 for(const k of [0,1]){
  const y=.8+rho*(k-.8);
  near(num('y'+k),100*y,.005001);
  near(num('saw'+k),100*y,.005001);
  near(num('see'+k),100*(20*y-3*k)/17,.005001);
  near(num('ind'+k),want);
  near(num('hid'+k),mix(want,100*k),.01);
 }
}
click('low');click('reset');
for(const name of ['dark','light','']){
 set('theme',name,'change');
 assert.equal(document.documentElement.dataset.theme,name||undefined);
}
staticDefault();
console.log('Verified '+tested+' control settings, '+paths+' pairs of curve coordinates and '+thresholds+' explicit ties.');
console.log('Checked illustration endpoints, loss costs, the 10/33 threshold, both rare-word boundaries, all three vote regimes, themes, reset, static defaults and link targets.');
