'use strict';
// Run with node test.cjs. Uses only local files and Node's standard library.
const assert = require('node:assert/strict');
const vm = require('node:vm');
const html = require('node:fs').readFileSync(process.argv[2]||require('node:path').join(__dirname,'../../../demo/decoding.html'),'utf8');
assert.doesNotMatch(html,/\bsrc=|\burl\(|\bfetch\(|\bimport\(|@import|\/Users\/|\.kam-research|PC-\d/i);
const scripts=[...html.matchAll(/<script>([\s\S]*?)<\/script>/g)];
assert.equal(scripts.length,1);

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
  'errors.html','https://github.com/Jibby2k1/KAM/tree/main/docs/research/learning-geometry/decoding',
  'index.html']);
for(const url of links)if(url.startsWith('#'))assert(elements[url.slice(1)],url);
for(const [,refs] of html.matchAll(/(?:\bfor|aria-labelledby|aria-describedby)="([^"]+)"/g))
  for(const id of refs.split(' '))assert(elements[id],id);
const env=vm.createContext({document:{getElementById:id=>elements[id],documentElement:{dataset:{}}}});
assert(!html.includes('@@'));
elements.checkpoint.value='32';
elements.width.value='0.5';
elements.features.value='joint';
vm.runInContext(scripts[0][1],env,{timeout:1000});
for(const id of ['controls','presets','themebox'])assert.equal(elements[id].hidden,false);
function eq(x,y,t=1e-12){assert(Math.abs(Number(x)-y)<t,x+' vs '+y)}
const v=id=>Number.parseFloat(elements[id].textContent.replace('−','-'));
const points=d=>d.match(/[0-9.e+-]+/g).map(Number);
function staticDefaults(){
 for(const [id,obj] of Object.entries(elements)){
  const tag=html.match(new RegExp('<[^>]* id="'+id+'"([^>]*)>([^<]*)'));
  assert(tag,id);
  if(obj.textContent!==undefined)assert.equal(tag[2],obj.textContent,id);
  for(const [name,x] of Object.entries(obj.attrs)){
   const a=tag[0].match(new RegExp(' '+name+'="([^"]+)"'));
   if(name==='class'&&!x&&!a)continue;
   assert(a,id+' '+name);
   assert.equal(a[1],String(x),id+' '+name);
  }
 }
}
staticDefaults();
const fs=require('node:fs'),path=require('node:path');
function csv(file){
 const rows=fs.readFileSync(path.join(__dirname,file),'utf8').trim().split(/\r?\n/);
 const header=rows.shift().split(',');
 return rows.map(s=>{
  const fields=s.split(',');
  assert.equal(header.length,fields.length);
  return Object.fromEntries(header.map((k,i)=>[k,fields[i]]));
 });
}
const readers=csv('readers.csv'),kernels=csv('kernels.csv');
assert.equal(readers.length,35);assert.equal(kernels.length,80);
for(const x of readers)assert(x.arm==='BW'&&x.world==='plus'&&x.shift==='neutral');
for(const x of kernels)assert(x.arm==='BW');
const number=(s,metric)=>{
 const a=readers.filter(r=>Number(r.step)===s&&r.metric===metric);
 assert.equal(a.length,1);return Number(a[0].mean);
};
const matrix=(s,f,width)=>{
 const a=kernels.filter(r=>Number(r.step)===s&&r.representation===f&&Number(r.width)===width);
 assert.equal(a.length,1);return Number(a[0].measure);
};
const steps=[0,1,16,32,96],widths=[.25,.5,1,2],modes=['joint','joint_scaled','joint_white'];
const theoretical=.8*Math.log(1.6)+.2*Math.log(.4);
let cases=0,marks=0;
const readout=(s,name)=>name==='shannon'?theoretical:Math.log(2)-number(s,name==='ideal'?'free_nll':'net_nll');
const epoch=(id,val)=>{
 elements[id].value=String(val);
 elements[id].handlers.change();
};
for(const [i,s] of steps.entries()){
 epoch('checkpoint',s);
 eq(number(s,'mutual_info'),theoretical);
 eq(number(s,'free_nll'),number(s,'bayes')+number(s,'span_gap'));
 eq(number(s,'net_nll'),number(s,'free_nll')+number(s,'head_gap'));
 const ideal=readout(s,'ideal'),net=readout(s,'net');
 assert(ideal<=theoretical&&net<=ideal);
 assert.equal(net<0,s===0||s===1);
 for(const [j,w] of widths.entries()){
  epoch('width',w);
  for(const [k,f] of modes.entries()){
   epoch('features',f);
   const d=env.state(s,w,f);
   eq(d.ideal,ideal);eq(d.net,net);eq(d.info,theoretical);
   eq(d.score,matrix(s,f,w));eq(d.row.scaled_white[j],matrix(s,'scaled_white',w));
   eq(d.row.scaled_white[j],matrix(s,'joint_white',w));
   eq(v('shannon'),theoretical,5.01e-7);eq(v('ideal'),ideal,5.01e-7);eq(v('net'),net,5.01e-7);
   eq(v('measure'),matrix(s,f,w),5.01e-7);
   const top=v('max-tick');
   eq(top,2*v('mid-tick'));
   for(const kind of ['shannon','ideal','net',...modes]){
    const vals=points(elements[kind+'-path'].attrs.d);
    assert.equal(vals.length,10);
    for(const [m,t] of steps.entries()){
     eq(vals[2*m],55+m*70);
     const y=modes.includes(kind)?231-198*matrix(t,kind,w)/top:213-900*readout(t,kind);
     eq(vals[2*m+1],y,5.01e-6);
     assert(y>=29&&y<=231);
     marks++;
    }
    if(modes.includes(kind))assert.equal(elements[kind+'-path'].attrs.class.includes('chosen'),kind===f);
   }
   for(const kind of ['ideal','net','kernel']){
    const at=elements[kind+'-dot'].attrs;
    eq(at.cx,55+i*70);
    eq(at.cy,kind==='kernel'?231-198*matrix(s,f,w)/top:213-900*readout(s,kind),5.01e-6);
   }
   for(const cursor of ['prediction','kernel'])eq(points(elements[cursor+'-cursor'].attrs.d)[0],55+i*70);
   let hit=0;
   for(const [q,width] of widths.entries())for(const [h,feature] of modes.entries()){
    const id='cell'+q+h;
    eq(v(id),matrix(s,feature,width),5.01e-7);
    if(elements[id].attrs.class.includes('target')){
     assert(q===j&&h===k);hit++;
    }
    assert(matrix(s,feature,width)>0&&matrix(s,feature,width)<Math.log(1.36));
   }
   assert.equal(hit,1);
   assert(elements.status.textContent.includes(net<0?'loses':'gains'));
   assert(!/undefined|NaN|Infinity/.test(elements.status.textContent+elements.restore.textContent));
   cases++;
  }
 }
}
assert.equal(cases,60);
assert(matrix(32,'joint',.25)>theoretical);
assert(matrix(32,'joint_scaled',.5)<matrix(32,'joint',.5));
for (const [b,s,f] of [['advance',0,'joint_white'],['reset',32,'joint'],['rescale',32,'joint_scaled'],['white',32,'joint_white'],['advance',96,'joint_white'],['reset',32,'joint']]){
 elements[b].handlers.click();eq(elements.checkpoint.value,s);assert.equal(elements.features.value,f);
}
for(const theme of ['dark','light','']){
 elements.theme.value=theme;elements.theme.handlers.change();
 assert.equal(env.document.documentElement.dataset.theme,theme||undefined);
}
staticDefaults();
console.log('PASS. All '+cases+' combinations, 80 matrix controls, 35 reader means, '+marks+' plotted coordinates and static fallback.');
console.log('PASS. Both whitening paths, exact entropy, loss decomposition, invariance, negative initial gains and all width tables.');
console.log('PASS. Navigation targets, theme, presets, markup structure, form labels and no external asset requests.');
