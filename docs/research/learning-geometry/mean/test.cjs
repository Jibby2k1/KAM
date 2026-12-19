'use strict';
// Run with node test.cjs. No browser, packages or internet required.
const assert = require('node:assert/strict');
const vm = require('node:vm');
const html = require('node:fs').readFileSync(require('node:path').join(__dirname,'../../../demo/mean.html'),'utf8');
assert.doesNotMatch(html,/\bsrc=|\burl\(|\bfetch\(|\bimport\(|@import|\/Users\/|\.kam-research|PC-\d/i);
const scripts=[...html.matchAll(/<script>([\s\S]*?)<\/script>/g)];
assert.equal(scripts.length,1);
const stack=[];
for(const [full,close,name] of html.matchAll(/<(\/?)([a-zA-Z]+)\b[^>]*>/g)){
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
  'https://github.com/Jibby2k1/KAM/tree/main/docs/research/learning-geometry/mean',
  'index.html','roles.html']);
for(const url of links)if(url.startsWith('#'))assert(elements[url.slice(1)],url);
for(const [,refs] of html.matchAll(/(?:\bfor|aria-labelledby|aria-describedby)="([^"]+)"/g))
  for(const id of refs.split(' '))assert(elements[id],id);
assert.match(html,/id="chance" type="range" min="0" max="100" step="1" value="50"/);
const env=vm.createContext({document:{getElementById:id=>elements[id],documentElement:{dataset:{}}}});
elements.bank.value='split';
elements.chance.value='50';
vm.runInContext(scripts[0][1],env,{timeout:1000});
for(const id of ['controls','presets','themebox'])assert.equal(elements[id].hidden,false);
const eq=(a,b,tol=1e-12)=>assert(Math.abs(a-b)<tol,a+' versus '+b);
const read=id=>parseFloat(elements[id].textContent.replace('−','-'));
const memories={
  split:[[.5,0],[.5,1],[.5,1]],
  identical:[[.5,0],[.5,0],[.5,0]],
  distinct:[[.5,0],[.6,0],[.7,0]]
};
function compare(bank,percent){
  const q=percent/100, data=env.evaluateMean(bank,q);
  const r=memories[bank].map(([p,label])=>[+(label===0)-p,+(label===1)-(1-p)]);
  const vertices=[];
  for(let mask=0;mask<8;mask++){
    const weights=[0,0,0];
    [[0,1],[0,2],[1,2]].forEach(([a,b],j)=>{
      const delta=(mask&(1<<j)?1:-1)/6;
      weights[a]+=delta;
      weights[b]-=delta;
    });
    eq(weights.reduce((x,y)=>x+y),0);
    assert(weights.reduce((x,y)=>x+Math.abs(y),0)<=2/3+1e-15);
    vertices.push([0,1].map(i=>weights.reduce((x,w,j)=>x+w*r[j][i],0)));
  }
  const optimum=f=>Math.max(...vertices.map(f));
  const foresight=optimum(([a,b])=>q*a+(1-q)*b);
  const hindsight=q*optimum(x=>x[0])+(1-q)*optimum(x=>x[1]);
  const mean=[0,1].map(i=>r.reduce((x,y)=>x+2*y[i]/9,0));
  eq(data.mean,mean[0]);eq(data.range,hindsight);eq(data.predictable,foresight);eq(data.gap,hindsight-foresight);
  const soft=([a,b])=>Math.exp(a)/(Math.exp(a)+Math.exp(b));
  const loss=p=>q*Math.log(2*p)+(1-q)*Math.log(2-2*p);
  // The log score is largest at p=q and increases monotonically toward q.
  const choices=vertices.map(soft);
  const best=[...choices];
  if(q>=Math.min(...choices)&&q<=Math.max(...choices))best.push(q);
  eq(data.centered.gain,Math.max(...best.map(loss)));
  eq(data.centered.p,soft([data.best,-data.best]));
  eq(data.pooled.p,soft(mean));eq(data.pooled.gain,loss(soft(mean)));
  assert(data.centered.gain>=-1e-12&&data.centered.gain<=data.predictable+1e-12);
  assert(Math.abs(data.best)<=hindsight+1e-12);
  elements.bank.value=bank;elements.bank.handlers.change();
  elements.chance.value=String(percent);elements.chance.handlers.input();
  assert.equal(elements.setting.textContent,percent+'%');
  for(const [id,value] of Object.entries({h:hindsight,b:foresight,gap:hindsight-foresight,average:mean[0],
      cp:100*data.centered.p,mp:100*soft(mean),cg:data.centered.gain,mg:loss(soft(mean))}))
    eq(read(id),value,id.endsWith('p')?.00501:.0000501);
  for(let j=0;j<3;j++){
    eq(elements['dot'+j].attrs.cx,225+200*r[j][0]);
    eq(data.errors[j],r[j][0]);
    assert.equal(elements['row'+j].textContent,Math.round(memories[bank][j][0]*100)+'% → '+(memories[bank][j][1]?'B':'A'));
  }
  eq(elements.choice.attrs.cx,170+375*data.best);
  eq(elements['mean-point'].attrs.x+6,170+375*mean[0]);
  const [left,right]=elements.span.attrs.d.match(/[0-9.]+/g).filter((_,i)=>i!==1).map(Number);
  eq(left,170-375*hindsight);eq(right,170+375*hindsight);
  eq(parseFloat(elements.kept.style.width),300*foresight,.00501);
  eq(parseFloat(elements.lost.style.width),300*(hindsight-foresight),.00501);
  assert(!/NaN|undefined|Infinity/.test(elements.interpret.textContent));
}
for(const bank of Object.keys(memories))for(let i=0;i<=100;i++)compare(bank,i);
for(const [id,expected] of [['worked',['53.33%','63.03%']],['agree',['50.00%','66.08%']],['reset',['50.00%','44.47%']]]){
  elements[id].handlers.click();
  assert.deepEqual([elements.cp.textContent,elements.mp.textContent],expected);
}
for(const key of ['h','b','gap','cp','mp','cg','mg','setting','average','bounds','row0','row1','row2']){
  const value=html.match(new RegExp('id="'+key+'"[^>]*>([^<]*)<'))[1];
  assert.equal(elements[key].textContent,value,'static '+key);
}
for(const theme of ['dark','light','']){
  elements.theme.value=theme;elements.theme.handlers.change();
  assert.equal(env.document.documentElement.dataset.theme,theme||undefined);
}
console.log('PASS. 303 states, eight independently enumerated routing extremes per state, both residual coordinates, exact constrained probability optimum and expected log gains.');
console.log('PASS. Geometry, displayed numbers, all presets, static fallback, theme, accessibility references, links, structural tag nesting and no network dependencies.');
