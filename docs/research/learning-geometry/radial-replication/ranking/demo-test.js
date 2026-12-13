const assert=require('node:assert/strict'),fs=require('node:fs');
const fields={};
const document={querySelectorAll:()=>[],getElementById:id=>fields[id]??=( {value:1,style:{}} )};
const code=fs.readFileSync('rank.html','utf8').split('<script>')[1].split('</script>')[0];
let n=0;
eval(code+`
for(let k=-20;k<=60;++k) for(let j=2;j<=50;++j){
 el('boost').value=k/20;el('beta').value=j/20;draw();
 const r=1+[40,20,-10,-20].filter(q=>q>k||q===k&&q>0).length;
 const L=Math.log([40,20,k,-10,-20].reduce((s,q)=>s+Math.exp((q-k)*j/400),0));
 assert(el('summary').textContent.startsWith('Rank '+r+' of 5'));
 assert(Math.abs(+el('minloss').value-Math.log(r))<.000501);
 assert(Math.abs(+el('extra').value+Math.log(r)-L)<.000501);
 assert(L<10);n++;
}`);
console.log(n,'settings verified')
