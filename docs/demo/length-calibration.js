(() => {
  const box=document.getElementById('temperature-geometry');
  if(!box) return;
  const find=s=>box.querySelector(s);
  const scale=find('[data-scale]'),edit=find('[data-edit]');
  function distribution(beta,e) {
    const weights=[1-e,.5+e,-.6].map(z=>Math.exp(z*beta));
    const total=weights.reduce((a,b)=>a+b);
    return weights.map(w=>w/total);
  }
  const position=([a,b,c])=>[210*a+50*b+370*c,30*a+307*(b+c)];
  const points=Array.from({length:296},(_,i)=>position(distribution((i+5)/100,0)).join(','));
  find('[data-path]').setAttribute('d','M'+points.join(' L'));
  function show() {
    const beta=scale.value/100,e=edit.value/100;
    function place(tag,p) {
      const [x,y]=position(p);
      find(tag).setAttribute('cx',x);
      find(tag).setAttribute('cy',y);
      return p.map((x,i)=>'ABC'[i]+' '+(100*x).toFixed(1)+'%').join(' · ');
    }
    const raw=place('[data-raw]',distribution(beta,0)),alt=place('[data-adjust]',distribution(1,e));
    find('output').textContent='Teal ×'+beta.toFixed(2)+'  '+raw+'   /   Orange edit '+e.toFixed(2)+'  '+alt;
  }
  for(const s of [scale,edit])s.addEventListener('input',show);
  show();
})();
