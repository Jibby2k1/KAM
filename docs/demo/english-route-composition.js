export function score(head, route, rule, weights) {
  let total = 0;
  for (let i = 0; i < 4; i += 1) {
    const a = weights[i], b = weights[i + 4], c = weights[i + 8];
    let hidden = a * route + b * rule + c;
    if (head === "silu") hidden += hidden * Math.tanh(hidden / 2);
    if (head === "quadratic") hidden += hidden * hidden;
    if (head === "product") hidden = a * (route * rule) + b * route + c;
    if (head === "key_dot") hidden = (a * route + c) * rule;
    total += hidden * weights[i + 12];
  }
  return total;
}

const plain = new Intl.NumberFormat(undefined, { maximumFractionDigits: 2 });
const signed = new Intl.NumberFormat(undefined, { maximumFractionDigits: 3, signDisplay: "exceptZero" });

function draw(canvas, head, weights, route, rule) {
  const ctx = canvas.getContext("2d");
  const left = 90, top = 28, width = 500, height = 262, size = 65;
  const values = Array.from({ length: size }, (_, row) =>
    Array.from({ length: size }, (_, col) =>
      score(head, -2 + 4 * col / (size - 1), 1.2 - 2.4 * row / (size - 1), weights)));
  const magnitude = Math.sqrt(values.flat().reduce((total, value) => total + value * value, 0) / (size * size));
  const x = value => left + width * (value + 2) / 4;
  const y = value => top + height * (1.2 - value) / 2.4;
  ctx.fillStyle = "#f7f7f3";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  for (const [row, line] of values.entries()) {
    for (const [col, value] of line.entries()) {
      const rate = Math.min(1, Math.abs(value) / Math.max(1e-12, magnitude * 1.7));
      const end = value > 0 ? [25, 137, 128] : [189, 95, 62];
      const rgb = [247, 247, 243].map((channel, i) => Math.round(channel + rate * (end[i] - channel)));
      ctx.fillStyle = `rgb(${rgb.join(",")})`;
      const x0 = Math.round(left + col * width / size), x1 = Math.round(left + (col + 1) * width / size);
      const y0 = Math.round(top + row * height / size), y1 = Math.round(top + (row + 1) * height / size);
      ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
    }
  }
  ctx.strokeStyle = "#34485a";
  ctx.strokeRect(left, top, width, height);
  ctx.setLineDash([5, 5]);
  for (const row of [-.8, .8]) {
    ctx.beginPath();
    ctx.moveTo(left, y(row));
    ctx.lineTo(left + width, y(row));
    ctx.stroke();
  }
  ctx.setLineDash([]);
  ctx.fillStyle = "#243548";
  ctx.font = "17px system-ui";
  ctx.textAlign = "right";
  for (const [value, label] of [[.8, "Keep"], [0, "0"], [-.8, "Switch"]]) {
    ctx.fillText(label, left - 8, y(value) + 6);
  }
  ctx.textAlign = "center";
  for (const value of [-2, -1, 0, 1, 2]) ctx.fillText(plain.format(value), x(value), top + height + 23);
  ctx.fillText("Article evidence score", left + width / 2, top + height + 52);
  ctx.beginPath();
  ctx.arc(x(route), y(rule), 6, 0, 2 * Math.PI);
  ctx.fillStyle = "#fff";
  ctx.fill();
  ctx.lineWidth = 2;
  ctx.stroke();
  ctx.lineWidth = 1;
}

if (typeof document !== "undefined") {
  const controls = document.getElementById("route-controls");
  const status = document.getElementById("route-status");
  const head = document.getElementById("route-head");
  const age = document.getElementById("route-age");
  const route = document.getElementById("route-input");
  const rule = document.getElementById("route-rule");
  fetch(new URL("media/english-route-checkpoints.json", document.baseURI))
    .then(response => {
      if (!response.ok) throw new Error("Unable to read composition checkpoints");
      return response.json();
    })
    .then(data => {
      if (data.study !== "kam-english-route-composition-v1") throw new Error("Unexpected checkpoint data");
      function show() {
        const index = Number(age.value);
        const row = data.records[head.value][index];
        const routeValue = Number(route.value), ruleValue = Number(rule.value);
        draw(document.getElementById("route-canvas"), head.value, row.weights, routeValue, ruleValue);
        document.getElementById("route-step-text").textContent = data.ages[index];
        document.getElementById("route-input-text").textContent = signed.format(routeValue);
        const bias = score(head.value, routeValue, ruleValue, row.weights);
        const choice = Math.abs(bias) < 1e-9 ? "Tie" : (bias > 0 ? "Article 1" : "Article 2");
        status.textContent = `${choice} at score ${signed.format(bias)}. This checkpoint solved ${plain.format(100 * row.strict)}% of held families in this seed.`;
      }
      age.max = String(data.ages.length - 1);
      age.value = age.max;
      for (const control of [head, age, route, rule]) control.addEventListener("input", show);
      controls.hidden = false;
      show();
    })
    .catch(() => { status.textContent = "The checkpoints could not load. The static comparison is shown above."; });
}
