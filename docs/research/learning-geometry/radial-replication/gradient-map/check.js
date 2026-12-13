const assert=require('node:assert/strict');
const el={};
global.document={getElementById:id=>el[id]??={selectedIndex:0,value:6}};
require('./gradient-map.js');
const csv=require('node:fs').readFileSync('effects.csv','utf8').trim().split('\n').slice(1).map(x=>x.split(','));
let n=0;
for(let m=0;m<2;m++)for(let k=0;k<7;k++)for(let s=0;s<2;s++)for(let v=0;v<6;v++){
 el['gm-model'].selectedIndex=m;
 el['gm-step'].value=k;
 el['gm-mode'].selectedIndex=v;
 el['gm-scale'].selectedIndex=s;
 el['gm-step'].oninput();
 const svg=el['gm-plot'].innerHTML;
 assert(!/NaN|undefined/.test(svg));
 assert.equal(svg.split('<rect').length,26);
 const vals=[...svg.matchAll(/font-size="15" fill="[^"]+">([^<]+)/g)].map(r=>+r[1]);
 for(let i=0;i<5;i++)for(let j=0;j<5;j++){
  const r=csv[((((m*7+k)*5+j)*2+s)*12+i+(v===2?5:0))];
  assert(Math.abs(+r[[5,6,5,7,8,9][v]]-vals[i*5+j])<.000501);
  n++;
 }
}
console.log(n,'grid entries checked');
