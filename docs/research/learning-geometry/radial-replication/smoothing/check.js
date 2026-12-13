const assert=require('node:assert/strict'),fs=require('node:fs'),elems={};
const document={getElementById:id=>elems[id]??={value:10},querySelectorAll:()=>[]};
const code=fs.readFileSync('smoothing.html','utf8').split('<script>')[1].split('</script>')[0];
eval(code+`
let n=0;
for(let p=51;p<=95;p++)for(let q=50;q<=99;q++)for(let a=0;a<=50;a++){
 const [m,sign]=set(p,q,a);assert.equal(sign, Math.sign(m-5000));if(q===50)assert.equal(sign,1);
 if(a===10)assert.equal(sign,Math.sign(9*(p-50)-(q-50))); n++;
}
get('tie').onclick();assert(get('verdict').textContent.includes('Exact tie'));
get('restore').onclick();assert(get('verdict').textContent.includes('Coffee'));
get('uniform').onclick();assert(get('verdict').textContent.includes('Tea'));
console.log(n,'combinations passed');
`);
