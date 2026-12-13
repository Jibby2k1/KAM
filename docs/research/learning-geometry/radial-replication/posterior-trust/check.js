const assert = require('node:assert/strict');
const elements = {};
global.document = {getElementById: id => elements[id] ??= {}};
require('./trust.js');
const click = key => elements['trust-'+key].onclick();
let checked=0;
for(let i=0;i<=16;i++) for(let j=0;j<=16-i;j++) for(const order of [false,true]){
  click('clear');
  const seq = Array(i).fill('surprise').concat(Array(j).fill('routine'));
  (order ? seq.reverse() : seq).forEach(click);
  const a=.2**i*.8**j, c=.8**i*.2**j;
  const s=elements['trust-text'].textContent;
  assert(s.includes((100*c/(a+c)).toFixed(2)+'%'));
  assert(s.includes((-Math.log2((a+c)/2)).toFixed(3)+' bits'));
  assert.equal(elements['trust-surprise'].disabled,i+j===16);
  checked++;
}
console.log(checked,'trajectories verified');
