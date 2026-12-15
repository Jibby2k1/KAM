(() => {
  const panel = document.getElementById('bend-coordinates');
  if (!panel) return;
  const s = panel.querySelector('input');
  const line = (id,x,y) => {
    const el = panel.querySelector('[data-' + id + ']');
    el.setAttribute('x2',135+90*x);
    el.setAttribute('y2',140-90*y);
  };
  function update() {
    const a = +s.value/100, x = .8+a, y=.5-a;
    line('q',x,1);
    line('k',1,y);
    panel.querySelector('output').textContent='Query ('+x.toFixed(2)+', 1)  ·  Key (1, '+y.toFixed(2)+')  ·  Score '+(x+y).toFixed(2);
  }
  s.addEventListener('input',update);
  update();
})();
