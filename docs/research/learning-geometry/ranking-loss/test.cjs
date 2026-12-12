const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const html = fs.readFileSync(path.join(__dirname,'section.html'),'utf8');
const elements = {};
for (const [, id] of html.matchAll(/id="(rank-[^"]+)"/g)) {
  assert(!elements[id]);
  elements[id]={value:1,addEventListener(k,f){this[k]=f;}};
}
global.document={getElementById:id=>elements[id]};
require('./access.js');
const el=id=>elements['rank-'+id];
assert.equal(el('closs').textContent,'0.5781');
for(let i=1;i<=80;i++){
  el('confidence').value=i/20;
  for(const v of [.1,1,50]){
    el('strength').value=v;
    el('strength').input();
    for(let j=0;j<3;j++){
      assert(parseFloat(el('p'+j).textContent)>50);
      assert.equal(parseFloat(el('c'+j).textContent)>50,j!==0);
    }
    assert(Number(el('ploss').textContent)>=.6325);
  }
}
assert(el('message').textContent.startsWith('Product'));
el('reset').click();
assert(el('message').textContent.startsWith('Temperature'));
console.log('240 slider pairs and reset passed');
