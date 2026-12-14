(() => {
  const c = [1, .33212974667549133, .6933386921882629, .12547838687896729,
    .6166821122169495, .11829915642738342, .6214755177497864,
    .6364503502845764, .651583194732666];
  const sum = a => a.reduce((x,y) => x+y, 0);
  const node = id => document.getElementById("fb-" + id);
  function simulate(kind, eps, rate) {
    const weights = kind === "wide" ? c : [1];
    const cells = weights.map(() => ({w:0, m:0, v:0}));
    let reader = 0;
    const predictions = [];
    for (let n=1; n<=161; n++) {
      const shift = sum(cells.map((p,i) => p.w * weights[i]));
      const p = 1 / (1 + Math.exp(-reader-shift));
      predictions.push(p);
      const error = p - (n<=80 ? .25 : rate);
      reader -= .02*error;
      cells.forEach((a,i) => {
        const g = weights[i]*error;
        a.m = .9*a.m + .1*g;
        a.v = .95*a.v + .05*g*g;
        const m = a.m/(1-.9**n), r = Math.sqrt(a.v/(1-.95**n));
        const multiplier = kind === "project" ? sum(c.map(x => x/(r+eps/x))) :
          (kind === "gain" ? sum(c) : 1)/(r+eps);
        a.w = .9998*a.w - .02*m*multiplier;
      });
    }
    return predictions;
  }
  const x = i => 60+570*i/160, y = p => 256-224*p;
  function render() {
    const rate = Number(node("rate").value)/100, eps = node("epsilon").checked ? .1 : 1e-8;
    node("label").textContent = Math.round(rate*100) + "%";
    node("target").setAttribute("d", "M60 "+y(.25)+" H345 V"+y(rate)+" H630");
    const data = {};
    for (const k of ["wide","project","single","gain"]) {
      const values = data[k] = simulate(k,eps,rate);
      if (k !== "project") {
        node(k).setAttribute("d", values.map((p,i) => (i?"L":"M")+x(i)+" "+y(p)).join(" "));
      } else {
        node(k).replaceChildren();
        values.forEach((p,i) => {
          if (i%8) return;
          const mark = document.createElementNS("http://www.w3.org/2000/svg","circle");
          mark.setAttribute("cx",x(i)); mark.setAttribute("cy",y(p)); mark.setAttribute("r",4);
          node(k).appendChild(mark);
        });
      }
    }
    const error = k => 100*Math.max(...data.wide.map((p,i) => Math.abs(p-data[k][i])));
    const fmt = v => v < .001 ? "less than 0.001" : v.toFixed(2);
    node("summary").textContent = "Largest gap from nine weights in percentage points — projected scalar " +
      fmt(error("project")) + ", fixed multiplier " + fmt(error("gain")) +
      ", ordinary scalar " + fmt(error("single")) + ".";
  }
  for (const k of ["rate","epsilon"]) node(k).addEventListener("input",render);
  render();
})();
