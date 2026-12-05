const root = document.querySelector("#english-checkpoint-geometry");

if (root) {
  const controls = root.querySelector(".atlas-controls");
  const head = root.querySelector("select");
  const age = root.querySelector("input");
  const label = root.querySelector("output");
  const status = root.querySelector("[role=status]");
  const [inputCanvas, updateCanvas, scoreCanvas, graphCanvas] = root.querySelectorAll("canvas");
  const colors = ["#008597", "#d2622d"];
  const ratio = (x) => `${(x * 100).toFixed(2)}%`;

  function clear(canvas) {
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = "#f5f7fa";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    return ctx;
  }

  function drawPlane(canvas, points, data, limit) {
    const ctx = clear(canvas);
    const middle = canvas.width / 2;
    const center = canvas.height / 2;
    const scale = (Math.min(middle, center) - 23) / limit;
    const screen = ([x, y]) => [middle + x * scale, center - y * scale];
    ctx.strokeStyle = "#cdd5de";
    ctx.beginPath();
    ctx.moveTo(middle, 8);
    ctx.lineTo(middle, canvas.height - 8);
    ctx.moveTo(8, center);
    ctx.lineTo(canvas.width - 8, center);
    ctx.stroke();
    ctx.strokeStyle = "#9aa8b6";
    for (const [left, right] of data.edges) {
      ctx.beginPath();
      ctx.moveTo(...screen(points[left]));
      ctx.lineTo(...screen(points[right]));
      ctx.stroke();
    }
    points.forEach((point, i) => {
      const [x, y] = screen(point);
      ctx.beginPath();
      ctx.arc(x, y, 4.5, 0, 2 * Math.PI);
      const parity = [...data.codes[i]].filter((digit) => digit === "1").length % 2;
      ctx.fillStyle = colors[parity];
      ctx.fill();
    });
  }

  function drawScores(canvas, margins, codes, limit) {
    const ctx = clear(canvas);
    const zero = canvas.height / 2 - 8;
    const scale = (zero - 18) / limit;
    const step = (canvas.width - 34) / codes.length;
    ctx.strokeStyle = "#526171";
    ctx.beginPath();
    ctx.moveTo(11, zero);
    ctx.lineTo(canvas.width - 11, zero);
    ctx.stroke();
    ctx.font = "12px system-ui";
    ctx.textAlign = "center";
    margins.forEach((value, i) => {
      const height = value * scale;
      const x = 17 + (i + 0.5) * step;
      ctx.fillStyle = value > 0 ? colors[0] : colors[1];
      ctx.fillRect(x - step * .3, Math.min(zero, zero - height), step * .6, Math.abs(height));
      ctx.fillStyle = "#223042";
      ctx.fillText(codes[i], x, canvas.height - 11);
    });
  }

  function drawConnectivity(canvas, radii, before, after) {
    const ctx = clear(canvas);
    const left = 31;
    const bottom = canvas.height - 31;
    const x = (radius) => left + (canvas.width - left - 15) * radius / radii.at(-1);
    const y = (count) => bottom - (bottom - 30) * (count - 1) / 7;
    ctx.strokeStyle = "#cdd5de";
    ctx.fillStyle = "#223042";
    ctx.font = "12px system-ui";
    for (const count of [1, 4, 8]) {
      ctx.fillText(count, 14, y(count) + 4);
      ctx.beginPath();
      ctx.moveTo(left, y(count));
      ctx.lineTo(canvas.width - 15, y(count));
      ctx.stroke();
    }
    ctx.fillText("Connection radius", left, canvas.height - 9);
    ctx.fillText("0", x(0), bottom + 15);
    ctx.fillText("2.5", x(2.5) - 16, bottom + 15);
    for (const [i, curve] of [before, after].entries()) {
      ctx.strokeStyle = i ? colors[1] : "#394655";
      ctx.setLineDash(i ? [6, 4] : []);
      ctx.lineWidth = 2;
      ctx.beginPath();
      curve.forEach((value, j) => {
        if (j === 0) ctx.moveTo(x(radii[j]), y(value));
        else ctx.lineTo(x(radii[j]), y(value));
      });
      ctx.stroke();
    }
    ctx.setLineDash([]);
    ctx.fillText("Solid · frozen", canvas.width - 105, 17);
    ctx.fillText("Dashed · transformed", canvas.width - 133, 34);
  }

  fetch(new URL("media/english-checkpoint-geometry.json", document.baseURI))
    .then((response) => {
      if (!response.ok) throw new Error("Checkpoint data unavailable");
      return response.json();
    })
    .then((data) => {
      const frames = Object.values(data.arms).flat();
      const updateLimit = Math.max(...frames.flatMap((frame) => frame.update.flat().map(Math.abs)));
      const inputLimit = Math.max(...data.input.flat().map(Math.abs));
      const scoreLimit = Math.max(...frames.flatMap((frame) => frame.margin.map(Math.abs)));
      drawPlane(inputCanvas, data.input, data, inputLimit);
      function update() {
        const index = Number(age.value);
        const frame = data.arms[head.value][index];
        label.value = data.ages[index];
        drawPlane(updateCanvas, frame.update, data, updateLimit);
        drawScores(scoreCanvas, frame.margin, data.codes, scoreLimit);
        drawConnectivity(graphCanvas, data.radii, data.input_h0, frame.h0);
        const pointMean = frame.points.reduce((sum, p) => sum + p, 0) / frame.points.length;
        const complete = Math.round(frame.families.reduce((sum, p) => sum + p, 0) * data.n);
        status.textContent = `Update ${data.ages[index]} · ${ratio(pointMean)} of individual views correct on average · ${complete} of ${data.n * data.seeds.length} fit–family outcomes complete. The three-cue interaction accounts for ${(100 * frame.third_order).toPrecision(3)}% of variation in the full transformed representation for the plotted seed.`;
      }
      controls.hidden = false;
      head.addEventListener("change", update);
      age.addEventListener("input", update);
      update();
    })
    .catch(() => {
      status.textContent = "Use the saved figure below to inspect the checkpoints.";
    });
}
