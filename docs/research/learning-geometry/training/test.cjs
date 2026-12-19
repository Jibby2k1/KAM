'use strict';
// Run with node test.cjs. Uses only local files and Node's standard library.
const assert = require('node:assert/strict');
const vm = require('node:vm');
const html = require('node:fs').readFileSync(require('node:path').join(__dirname,'../../../demo/training.html'),'utf8');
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
  'https://github.com/Jibby2k1/KAM/tree/main/docs/research/learning-geometry/training',
  'index.html','mean.html']);
for(const url of links)if(url.startsWith('#'))assert(elements[url.slice(1)],url);
for(const [,refs] of html.matchAll(/(?:\bfor|aria-labelledby|aria-describedby)="([^"]+)"/g))
  for(const id of refs.split(' '))assert(elements[id],id);
const env=vm.createContext({document:{getElementById:id=>elements[id],documentElement:{dataset:{}}}});
const controls={truth:[5,95,5,50],strength:[0,2,.05,1],offset:[0,100,5,100]};
for(const [key,[min,max,step,value]] of Object.entries(controls)){
  assert(html.includes('id="'+key+'" type="range" min="'+min+'" max="'+max+'" step="'+step+'" value="'+value+'"'));
  elements[key].value=String(value);
}
vm.runInContext(scripts[0][1],env,{timeout:1000});
for(const id of ['controls','presets','themebox'])assert.equal(elements[id].hidden,false);
const eq=(a,b,tol=1e-12)=>assert(Math.abs(a-b)<tol,a+' versus '+b);
const read=id=>parseFloat(elements[id].textContent.replace('−','-'));
const pathValues=d=>d.match(/[−+\d.e-]+/g).map(Number);
const expected=(r,x,y)=>r*x+(1-r)*y;
function independent(r,s,c) {
  // Work directly with the unnormalised pair (r times exp(edit), 1-r).
  function yes(edit){
    const first=r*Math.exp(edit);
    return first/(first+1-r);
  }
  const a0=yes(0),a1=yes(s),b0=yes(-c*s),b1=yes((1-c)*s);
  const xa=Math.log(a1/a0),xb=Math.log(b1/b0);
  const ya=Math.log((1-a1)/(1-a0)),yb=Math.log((1-b1)/(1-b0));
  const ga=expected(r,xa,ya),gb=expected(r,xb,yb);
  const score=p=>expected(r,Math.log(p),Math.log(1-p));
  const interaction=gb-ga,deployed=score(b1)-score(a0);
  return {a0,a1,b0,b1,xa,xb,ya,yb,ga,gb,interaction,deployed};
}
function staticCheck(){
  for(const key of ['a0','a1','b0','b1','ga','gb','gx-a','gx-b','gy-a','gy-b','ix','iy','interaction','deployed',
      'truth-read','strength-read','offset-read','top','bottom','reading','row-a','row-b']){
    const value=html.match(new RegExp('id="'+key+'"[^>]*>([^<]*)<'))[1];
    assert.equal(elements[key].textContent,value,'static '+key);
  }
  for(const key of ['blue-path','orange-path','cursor','truth-mark']){
    const value=html.match(new RegExp('id="'+key+'"[^>]* d="([^"]+)"'))[1];
    assert.equal(elements[key].attrs.d,value,'static '+key);
  }
}
staticCheck();
let states=0,points=0;
const set=(id,value)=>{elements[id].value=String(value);elements[id].handlers.input();};
for(let chance=5;chance<=95;chance+=5){
  const r=chance/100;
  set('truth',chance);
  for(let j=0;j<=40;j++){
    const s=j/20;
    set('strength',s);
    const dmax=read('top');
    eq(dmax,-read('bottom'));
    assert(dmax>0);
    const line1=pathValues(elements['blue-path'].attrs.d);
    const line2=pathValues(elements['orange-path'].attrs.d);
    assert.equal(line1.length,202);assert.equal(line2.length,202);
    let lastI=-1,lastD=-2;
    for(let t=0;t<=100;t++){
      const c=t/100;
      const d=independent(r,s,c);
      const x=75+263*c;
      const y=v=>90-70*v/dmax;
      eq(line1[2*t],x);eq(line2[2*t],x);
      eq(line1[2*t+1],y(d.interaction),.000501);
      eq(line2[2*t+1],y(d.deployed),.000501);
      assert(line1[2*t+1]>=20&&line1[2*t+1]<=90);
      assert(line2[2*t+1]>=90&&line2[2*t+1]<=160);
      assert(d.interaction>=lastI-1e-13&&d.deployed>=lastD-1e-13);
      lastI=d.interaction;lastD=d.deployed;points++;
      if(t%5)continue;
      set('offset',t);
      const got=env.evaluateTraining(r,s,c);
      for(const [key,v] of Object.entries(d))eq(got[key],v);
      eq(d.interaction,d.xb-d.xa);eq(d.interaction,d.yb-d.ya);
      assert(d.deployed<=1e-12&&d.interaction>=-1e-12);
      if(t===100){
        eq(d.a0,d.b1);eq(d.deployed,0);
        if(s>0)assert(d.interaction>0);
        const kl=p=>r*Math.log(r/p)+(1-r)*Math.log((1-r)/(1-p));
        eq(kl(d.b0)+kl(d.a1),d.interaction);
      }
      if(t===0||s===0)eq(d.interaction,0);
      if(s>0&&t<100)assert(d.deployed<0);
      const h=1e-5;
      const slope=(env.evaluateTraining(r,s,c+h).interaction-env.evaluateTraining(r,s,c-h).interaction)/(2*h);
      eq(slope,s*(d.b1-d.b0),1e-9);
      for(const id of ['a0','a1','b0','b1'])eq(read(id),100*d[id],.00501);
      for(const [id,k] of Object.entries({ga:'ga',gb:'gb','gx-a':'xa','gx-b':'xb','gy-a':'ya','gy-b':'yb',
          ix:'interaction',iy:'interaction',interaction:'interaction',deployed:'deployed'})){
        eq(read(id),d[k],.00000501);
        if(Math.abs(d[k])>1e-12)assert.equal(Math.sign(read(id)),Math.sign(d[k]));
      }
      eq(read('truth-read'),chance);eq(read('strength-read'),s);eq(read('offset-read'),t);
      eq(elements['blue-marker'].attrs.cx,x);eq(elements['orange-marker'].attrs.x+5,x);
      eq(elements['blue-marker'].attrs.cy,y(d.interaction),1e-8);
      eq(elements['orange-marker'].attrs.y+5,y(d.deployed),1e-8);
      eq(pathValues(elements['cursor'].attrs.d)[0],x);
      eq(pathValues(elements['truth-mark'].attrs.d)[0],20+320*r);
      for(const row of ['a','b']){
        const from=20+320*d[row+'0'],to=20+320*d[row+'1'];
        eq(elements[row+'-start'].attrs.cx,from);
        eq(elements[row+'-finish'].attrs.x+7,to);
        const [x1,yy,x2]=pathValues(elements[row+'-travel'].attrs.d);
        eq(x1,from);eq(x2,to);eq(yy,row==='a'?60:130);
      }
      for(const id of ['positions-description','curves-description','reading'])assert(!/NaN|undefined|Infinity/.test(elements[id].textContent));
      states++;
    }
  }
}
for(const [key,t] of [['none',0],['full',100],['half',50]]){
  elements[key].handlers.click();
  eq(read('offset-read'),t);eq(read('strength-read'),2);eq(read('truth-read'),95);
}
elements.reset.handlers.click();
staticCheck();
for(const theme of ['dark','light','']){
  elements.theme.value=theme;elements.theme.handlers.change();
  assert.equal(env.document.documentElement.dataset.theme,theme||undefined);
}
assert.equal(states,16359);assert.equal(points,78679);
console.log('PASS. '+states+' slider combinations, '+points+' points on each curve, four independently normalized probabilities, both possible labels and expected gains.');
console.log('PASS. Label invariance, strict full compensation interaction for positive votes, KL sum, monotonicity, derivative, no end-to-end gain and exact tie at full compensation.');
console.log('PASS. Both diagrams, display rounding, controls, presets, reset, static defaults, markup nesting, local references, accessibility targets, theme and no network dependencies.');
