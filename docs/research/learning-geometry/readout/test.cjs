// Node standard library only. Run node test.cjs [path/to/readout.html].
'use strict';
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path'),vm=require('node:vm');
const page=fs.readFileSync(process.argv[2]||path.join(__dirname,'readout.html'),'utf8');
assert.doesNotMatch(page,/@@|\bsrc=|\bfetch\(|@import|url\(|innerHTML|localStorage/i);
const scripts=[...page.matchAll(/<script>([\s\S]*?)<\/script>/g)];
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
 e[id]={tag,value:(tag.match(/value="([^"]+)"/)||['',''])[1],attrs:{},handlers:{},hidden:tag.includes(' hidden'),
  setAttribute(k,v){this.attrs[k]=v},addEventListener(k,f){this.handlers[k]=f}};
}
const urls=new Set();
for(const [,href] of clean.matchAll(/\bhref="([^"]+)"/g)){
 if(href.startsWith('#'))assert(e[href.slice(1)],href);
 else urls.add(href);
}
assert.deepEqual([...urls].sort(),['compensation.html','https://github.com/Jibby2k1/KAM/tree/main/docs/research/learning-geometry/readout','index.html']);
for(const [,refs] of clean.matchAll(/(?:aria-labelledby|aria-describedby|\bfor)="([^"]+)"/g))
 for(const id of refs.split(' '))assert(e[id],id);
const document={getElementById:id=>e[id],documentElement:{dataset:{}}};
const box={document};
vm.runInNewContext(scripts[0][1],box,{timeout:2000});
for(const id of ['adjust','experiments','themebox'])assert(!e[id].hidden);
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
const content=id=>e[id].textContent;
const nums=s=>s.replaceAll('−','-').match(/-?\d+(?:\.\d+)?/g).map(Number);
const num=id=>nums(content(id))[0];
const width=id=>parseFloat(e[id].attrs.style.slice(6));
const presets={shift:[3,1],stretch:[2,-2],collapse:[3,3],reverse:[-1,1]};
function checkControls(u,v,b,t){
 const x=u*t+b,y=v*t+b;
 near(num('bt'),b);near(num('tt'),t);
 near(num('delta'),t*(u-v));
 const pair=nums(content('edit'));
 [u,v,x,y].forEach((n,i)=>near(pair[i],n));
 const l=num('xp');near(num('xm'),-l);near(num('ym'),-l);near(num('yp'),l);
 assert(l>=Math.max(4,Math.abs(x),Math.abs(y)));
 const xpix=a=>194+134*a/l,ypix=a=>152-134*a/l;
 near(+e.point.attrs.cx,xpix(x),.000006);near(+e.point.attrs.cy,ypix(y),.000006);
 let [a,c,z,d]=nums(e.line.attrs.d);
 for(const [i,j] of [[a,c],[z,d]]){
  assert(i>=60&&i<=328&&j>=18&&j<=286);
  near((i-194-152+j)*l/134,x-y,.000002);
 }
 const link=nums(e.distance.attrs.d);
 [xpix(x),ypix(y),xpix(1),ypix(-1)].forEach((n,i)=>near(n,link[i],.000006));
 const mark=nums(e.target.attrs.d);
 near(mark[0],xpix(1),.000006);near(mark[1],ypix(-1),.000006);
 for(const [i,h] of [x,y].entries()){
  const p=Math.exp(h)/(1+Math.exp(h));
  near(num('r'+i),h);
  near(width('bar'+i),100*p,.00000006);
  if(p>.9995)assert.equal(content('p'+i),'Over 99.9%');
  else if(p<.0005)assert.equal(content('p'+i),'Under 0.1%');
  else near(num('p'+i),100*p,.050001);
 }
 const error=((x-1)**2+(y+1)**2)/2;
 const centered=(t*(u-v)/2-1)**2;
 near(error,(b+t*(u+v)/2)**2+centered);
 assert.equal(content('status').startsWith('Both forecasts match'),error<1e-12);
 return error;
}
let states=0,projections=0;
for(const [mode,[u,v]] of Object.entries(presets)){
 click(mode);
 for(const k in presets)assert.equal(e[k].attrs['aria-pressed'],String(k===mode));
 for(let j=5;j<=40;j++){
  const t=j/20;
  set('scale',t);
  let best=Infinity;
  for(let i=-120;i<=120;i++){
   const b=i/20;
   set('bias',b);best=Math.min(best,checkControls(u,v,b,t));states++;
  }
  click('project');const b=+e.bias.value;
  near(b,-t*(u+v)/2);
  near(checkControls(u,v,b,t),best);
  projections++;
 }
 click('match');
 const cost=checkControls(u,v,+e.bias.value,+e.scale.value);
 if(u>v)near(cost,0);
 else if(u===v){near(cost,1);near(num('p0'),50);near(num('p1'),50)}
 else assert(cost>1);
}
click('reset');staticDefault();
const fixtures={
WebD:[[2.6136787483321418,2.6280060107572845,2.629644650917194,2.6341996921768724],[0.0005996871132694703,0.00948157703588437,0.00017898518268798076],[0.010893915269352296,0.01808542089998639,0.0014415697137382946,0.007920185036089551]],
WebP:[[2.613660019260934,2.6279864812980493,2.6296309316461493,2.634186378022124],[0.0005998633525939717,0.009481456674896345,0.0001790319730470172],[0.010830601387919475,0.01790532079260557,0.0013487010806431303,0.007913580974716328]],
TechnicalD:[[2.685560902254137,2.699474476881461,2.698651502623712,2.7033597670345446],[0.0001731654746796536,0.009347549679069997,0.000032971597752379305],[0.011800283844620629,0.016134331611877138,0.0027216459211249723,0.00678813226018228]],
TechnicalP:[[2.685533035842575,2.6994463256549732,2.698624958166308,2.7033341404600435],[0.00017335342579903685,0.00934796242776732,0.00003312077663982727],[0.01179642789890835,0.016167063725193793,0.0027576064100675317,0.006753696440154114]]
};
const cases=JSON.parse(page.match(/const cases=(.*);/)[1]);
assert.deepEqual(Object.keys(cases).sort(),Object.keys(fixtures).sort());
const flags=[1,2,4,8,16];
function orders(xs){return xs.length?xs.flatMap(k=>orders(xs.filter(x=>x!==k)).map(p=>[k,...p])):[[]]}
let tracked=0;
for(const family of ['Web','Technical'])for(const kind of ['D','P']){
 click(family);click(kind);
 const key=family+kind,[raw,shares,bounds]=fixtures[key];
 for(const k of ['Web','Technical','D','P'])assert.equal(e[k].attrs['aria-pressed'],String(k===family||k===kind));
 const values=cases[key].values;
 assert.equal(values.length,32);
 assert(values.every(v=>Number.isFinite(v)&&v>0));
 [0,8,23,31].forEach((ix,i)=>{
  near(values[ix],raw[i]);
  near(num('bpb'+i),raw[i],.000000501);
  near(num('gap'+i),1000*(raw[i]-raw[0]),.005001);
  near(width('gap'+i+'bar'),100000*(raw[i]-raw[0])/22,.00000051);
  assert(width('gap'+i+'bar')>=0&&width('gap'+i+'bar')<=100);
 });
 const got=box.account(values);
 const total=shares.reduce((a,b)=>a+b,0),gap=raw[3]-raw[0],fix=raw[3]-raw[2];
 ['norm','matrix','offset'].forEach((id,i)=>{
  near(got[i],shares[i],1e-12);near(num(id),shares[i]*1000,.005001);
 });
 near(num('head'),1000*total,.005001);
 near(num('ins'),1000*(raw[1]-raw[0]),.005001);
 near(num('fix'),1000*fix,.005001);
 [...nums(content('ins-ci')),...nums(content('fix-ci'))].forEach((x,i)=>near(x,1000*bounds[i],.005001));
 [shares[1]/total,shares[1]/gap,fix/gap].forEach((x,i)=>near(nums(content('share'))[i],100*x,.050001));
 for(const order of orders(flags)){
  let current=0;const delta={};
  for(const bit of order){delta[bit]=values[current+bit]-values[current];current+=bit}
  assert(delta[8]>delta[16]&&delta[8]>delta[4]&&delta[8]>0);tracked++;
 }
}
click('D');click('Web');
for(const name of ['dark','light','']){
 set('theme',name,'change');
 assert.equal(document.documentElement.dataset.theme,name||undefined);
}
staticDefault();
console.log('Verified '+states+' forecast settings, '+projections+' perpendicular projections, four repair cases and the full context-gap identity.');
console.log('Checked all four panels by architecture, 16 direct endpoints, 8 simultaneous intervals, 12 nested shares, '+tracked+' unrestricted orderings, charts, static fallbacks, reset, themes and links.');
