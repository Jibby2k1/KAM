const assert = require('node:assert/strict');
const nodes = {};
global.document = {getElementById: id => nodes[id.slice(6)] ??= {addEventListener(k,f) {this.update=f;}}};
require('./prior-mean.js');
for (let m=1;m<=7;m+=0.25) {
  let first;
  for(let b=-3;b<=3;b+=0.25){
    nodes.middle.value=m;
    nodes.offset.value=b;
    nodes.offset.update();
    const result=nodes.totals.textContent;
    assert(!/NaN|undefined|Infinity/.test(nodes.chart.innerHTML+result));
    const ratio=Number(result.match(/ratio is ([0-9.]+)/)[1]);
    assert(ratio>=1 && ratio<=2);
    if (m===5) assert(result.includes('4.00 using the past and 2.00 offline'));
    first ??= result;
    assert.equal(result,first);
  }
}
console.log('625 settings passed');
