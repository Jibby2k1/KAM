(() => {
  const get = id => document.getElementById('odds-' + id);
  const demo = get('demo');
  if (!demo) return;
  const mass = get('mass'), share = get('share'), unlock = get('unlock');
  function update() {
    share.disabled = !unlock.checked;
    const m = Number(mass.value)/100;
    const r = unlock.checked ? Number(share.value)/100 : 2/3;
    share.setAttribute('aria-valuetext', unlock.checked ? share.value+' percent' : 'Fixed at two thirds');
    const values = {to: m*r, tea: m*(1-r), other: 1-m};
    for (const [name, value] of Object.entries(values)) {
      get(name).setAttribute('width', String(350*value));
      get(name+'-value').textContent = (100*value).toFixed(1)+'%';
    }
    const group = Math.log(m/0.3);
    const inside = Math.log((1-r)*3);
    const fmt = x => Math.abs(x)<0.0005 ? '0.000' : (x>0?'+':'')+x.toFixed(3);
    get('score').textContent = 'If “tea” is correct, the gain is '+fmt(group+inside)+
      ' nats. The group contributes '+fmt(group)+' and the choice inside it contributes '+fmt(inside)+'.';
  }
  [mass, share, unlock].forEach(el => el.addEventListener('input', update));
  update();
  demo.hidden = false;
})();
