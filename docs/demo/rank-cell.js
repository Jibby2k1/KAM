(() => {
  const lab = document.querySelector("[data-rank-cell]");
  if (!lab) return;
  const canvas = lab.querySelector("canvas");
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const angle = lab.querySelector("[data-rank-angle]");
  const travel = lab.querySelector("[data-rank-travel]");
  const state = lab.querySelector("[data-rank-state]");
  const angleText = lab.querySelector("[data-rank-angle-text]");
  const travelText = lab.querySelector("[data-rank-travel-text]");
  const radians = Math.PI / 180;
  const keys = [0, 43, 100, 183, 247, 310].map((deg, i) => ({
    id: String.fromCharCode(65 + i),
    vector: [Math.cos(deg * radians), Math.sin(deg * radians)],
    useful: i === 0 || i === 2,
  }));
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1];
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1]];
  const move = (a, b, t) => [a[0] + t * b[0], a[1] + t * b[1]];
  const rank = (q) => [...keys].sort((a, b) => dot(q, b.vector) - dot(q, a.vector));
  const pixels = ([x, y]) => [260 + x * 115, 163 - y * 115];

  function segment(a, b, color, width, dash = []) {
    ctx.beginPath();
    ctx.setLineDash(dash);
    ctx.moveTo(...pixels(a));
    ctx.lineTo(...pixels(b));
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.stroke();
    ctx.setLineDash([]);
  }

  function point(a, radius, fill, outline = fill) {
    ctx.beginPath();
    ctx.arc(...pixels(a), radius, 0, 2 * Math.PI);
    ctx.fillStyle = fill;
    ctx.strokeStyle = outline;
    ctx.lineWidth = 2;
    ctx.fill();
    ctx.stroke();
  }

  function draw() {
    const theta = Number(angle.value) * radians;
    const amount = Number(travel.value) / 100;
    const q = [Math.cos(theta), Math.sin(theta)];
    const original = rank(q);
    let face = { radius: Infinity };
    original.slice(0, 2).forEach((a) => {
      original.slice(2).forEach((b) => {
        const difference = sub(b.vector, a.vector);
        const norm = Math.hypot(...difference);
        const normal = difference.map((x) => x / norm);
        const radius = Math.max(0, -dot(q, normal));
        if (radius < face.radius) face = { radius, normal, a, b };
      });
    });
    const boundary = move(q, face.normal, face.radius);
    const current = move(q, face.normal, amount * face.radius);
    const selected = rank(current).slice(0, 2);
    const bits = selected.map(({ id }) => id).sort().join(" + ");
    const start = original.slice(0, 2).map(({ id }) => id).sort().join(" + ");
    const contains = selected.some(({ useful }) => useful);
    angleText.textContent = `${angle.value}°`;
    travelText.textContent = `${travel.value}%`;
    state.textContent = `Boundary distance ${face.radius.toFixed(3)}. Keys ${start} → ${bits}. ` +
      (contains ? "A selected key holds the answer." : "The selected keys lack the answer.");

    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = "#fafbf9";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.beginPath();
    ctx.arc(...pixels([0, 0]), 115, 0, 2 * Math.PI);
    ctx.lineWidth = 1;
    ctx.strokeStyle = "#bbc7c7";
    ctx.stroke();
    segment([-1.49, 0], [1.49, 0], "#e2e7e5", 1);
    segment([0, -1.22], [0, 1.22], "#e2e7e5", 1);
    const tangent = [-face.normal[1], face.normal[0]];
    segment(tangent.map((x) => -1.24 * x), tangent.map((x) => 1.24 * x), "#aa5a30", 1.8, [6, 4]);
    segment(q, boundary, "#aa5a30", 3);
    segment([0, 0], current, "#216873", 2);
    ctx.font = "15px system-ui";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    keys.forEach(({ id, useful, vector }) => {
      const active = selected.some((item) => item.id === id);
      point(vector, active ? 7 : 5, active ? "#216873" : "#fafbf9", "#216873");
      ctx.fillStyle = "#182332";
      ctx.fillText(id + (useful ? " ★" : ""), ...pixels(vector.map((x) => 1.17 * x)));
    });
    point(q, 6, "#fafbf9", "#182332");
    point(boundary, 4, "#aa5a30");
    point(current, 5, "#216873");
    const legend = [
      [32, "#216873", "Filled key = selected"],
      [245, "#aa5a30", `Tie boundary for ${face.a.id} and ${face.b.id}`],
    ];
    ctx.textAlign = "left";
    legend.forEach(([x, color, label]) => {
      ctx.fillStyle = color;
      ctx.fillText(label, x, 319);
    });
  }

  angle.addEventListener("input", draw);
  travel.addEventListener("input", draw);
  draw();
  lab.hidden = false;
})();
