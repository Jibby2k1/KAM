(() => {
  const el = name => document.getElementById("rs-" + name);
  function update() {
    const p = Number(el("amount").value)/100;
    const entropy = -p*Math.log(p)-(1-p)*Math.log1p(-p);
    el("entropy").textContent = entropy.toFixed(4) + " nats";
    el("percent").textContent = (100*p).toFixed(0)+"%";
    for (const [key,a] of [["left",p],["right",1-p]]) {
      el(key+"-bar").value=a;
      const slope=.5-a;
      el(key).textContent = (100*a).toFixed(0)+"% on A  ·  slope "+(slope>0?"+":"")+slope.toFixed(2);
    }
  }
  el("amount").addEventListener("input",update);
  update();
})();
