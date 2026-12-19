'use strict';
// Run with node test.cjs. Uses only local files and Node's standard library.
const assert = require('node:assert/strict');
const vm = require('node:vm');
const html = require('node:fs').readFileSync(require('node:path').join(__dirname,'../../../demo/errors.html'),'utf8');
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
  'https://github.com/Jibby2k1/KAM/tree/main/docs/research/learning-geometry/errors',
  'index.html','levels.html']);
for(const url of links)if(url.startsWith('#'))assert(elements[url.slice(1)],url);
for(const [,refs] of html.matchAll(/(?:\bfor|aria-labelledby|aria-describedby)="([^"]+)"/g))
  for(const id of refs.split(' '))assert(elements[id],id);
const env=vm.createContext({document:{getElementById:id=>elements[id],documentElement:{dataset:{}}}});
assert(!html.includes('@@'));
elements.delta.value='0.3';
elements.adjust.value='0.3';
vm.runInContext(scripts[0][1],env,{timeout:1000});
for(const id of ['controls','presets','themebox'])assert.equal(elements[id].hidden,false);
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
function direct(d,a){
 const cases=[];
 const cells=[], totals=[0,0];
 let score=0,direction=0,mean=0,marginalA=0,marginalB=0;
 for (const A of [1,-1])for(const B of [1,-1]){
  const row=[];
  for(const y of [0,1]){
   const event=(A===B)===(y===1);
   const w=(event ? .5+d : .5-d)/4;
   const prediction=event ? .5+a : .5-a;
   const residual=y-.5;
   const sample={A,B,y,w,residual};
   cases.push(sample);
   row.push(w);
   totals[y]+=w;
   direction+=w*residual*A*B;
   marginalA+=w*residual*A;
   marginalB+=w*residual*B;
   mean+=w*residual;
   score+=w*(Math.log(prediction)-Math.log(.5));
  }
  cells.push(row);
 }
 let joint=0,marginal=0;
 for (const u of cases)for(const z of cases){
  if(u.residual===z.residual){
   marginal+=u.w*z.w;
   if(u.A===z.A&&u.B===z.B)joint+=u.w*z.w;
  }
 }
 return {joint,marginal,cells,totals,direction,mean,marginalA,marginalB,score};
}
let n=0,pointsChecked=0,overshoots=0;
for(let j=-40;j<=40;j++){
 const d=j/100;
 elements.delta.value=String(d);elements.delta.handlers.input();
 eq(v('delta-read'),d);
 const path=points(elements['gain-line'].attrs.d);
 assert.equal(path.length,162);
 const best=direct(d,d);
 const worst=direct(d,-d);
 const check=direct(-d,d);
 eq(check.joint,best.joint);
 eq(check.direction,-best.direction);
 eq(best.marginal,.5);eq(best.mean,0);eq(best.marginalA,0);eq(best.marginalB,0);
 eq(best.direction,d);eq(best.joint,.125+.5*d*d);
 eq(best.score,Math.log(2)+(.5+d)*Math.log(.5+d)+(.5-d)*Math.log(.5-d));
 eq(best.score-worst.score,2*d*Math.log((.5+d)/(.5-d)));
 eq((env.gain(d,1e-6)-env.gain(d,-1e-6))/2e-6,4*d,1e-9);
 eq(v('joint'),100*best.joint,.00051);
 eq(v('direction-read'),d);
 eq(v('no-total'),50);eq(v('yes-total'),50);
 for(let i=0;i<4;i++)for(const k of [0,1]){
  eq(v('mass'+i+k),100*best.cells[i][k],.00001);
  eq(elements['bar'+i+k].attrs.width,432*best.cells[i][k]);
 }
 for(let i=-40;i<=40;i++){
  const a=i/100;
  const raw=direct(d,a);
  elements.adjust.value=String(a);elements.adjust.handlers.input();
  const test=env.calc(d,a);
  eq(test.score,raw.score);eq(test.best,best.score);eq(test.wrong,worst.score);
  eq(test.joint,raw.joint);eq(test.moment,raw.direction);
  eq(v('gain-read'),raw.score,.000000501);
  eq(v('best-read'),best.score,.000000501);
  eq(v('wrong-read'),worst.score,.000000501);
  eq(v('adjust-read'),a);
  eq(v('truth-plus'),50+100*d);
  eq(v('truth-minus'),50-100*d);
  eq(v('forecast-plus'),50+100*a);
  eq(v('forecast-minus'),50-100*a);
  assert.equal(elements['gain-line'].attrs.d.match(/[ML]/g).length,81);
  const x=path[(i+40)*2], y=path[(i+40)*2+1];
  eq(x,55+(i+40)*3.5);eq(y,82-120*raw.score,.000501);
  assert(x>=55&&x<=335&&y>=33&&y<=255);
  eq(elements['your-point'].attrs.cx,x);
  eq(elements['your-point'].attrs.cy,82-120*raw.score,.00000501);
  eq(elements['best-point'].attrs.cx,195+350*d);
  eq(elements['best-point'].attrs.cy,82-120*best.score,.00000501);
  if(d!==a)assert(raw.score<best.score);
  if(d*a<0)assert(raw.score<0);
  if(!a)eq(raw.score,0);
  if(a*d>0&&raw.score<0){
   assert(elements.status.textContent.includes('too far'));overshoots++;
  }
  assert(!/NaN|Infinity|undefined/.test(elements.status.textContent+elements['curve-desc'].textContent));
  n++;pointsChecked++;
 }
}
assert(n===6561&&overshoots>0);
for(const [btn,d,a] of [['reset',.3,.3],['reverse',-.3,.3],['match',-.3,-.3],['wrong',-.3,.3],['null',0,.3],['zero',0,0],['reset',.3,.3]]){
 elements[btn].handlers.click();
 eq(v('delta-read'),d);eq(v('adjust-read'),a);
 eq(v('gain-read'),direct(d,a).score,.000000501);
}
for(const theme of ['dark','light','']){
 elements.theme.value=theme;elements.theme.handlers.change();
 assert.equal(env.document.documentElement.dataset.theme,theme||undefined);
}
defaults();
eq(v('joint'),17);eq(v('gain-read'),.192745);eq(v('wrong-read'),-.639032);
console.log('PASS. All '+n+' slider settings, '+pointsChecked+' plotted values and '+overshoots+' harmful overshoots.');
console.log('PASS. Independent eight-event and 64-pair enumeration, marginal and joint collisions, signed moments, optimality, static values, axes and markers.');
console.log('PASS. Presets, reset, theme, accessibility references, links, markup nesting, outcome insertion point and asset isolation.');
