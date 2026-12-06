(() => {
  const lab = document.querySelector("[data-gate-mixture]");
  if (!lab) return;
  const slider = lab.querySelector("input");
  const weight = lab.querySelector("[data-gate-weight]");
  const result = lab.querySelector("[data-gate-result]");
  const canvas = lab.querySelector("canvas");
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const baseline = 0.02;
  const mix = (gate, p) => (1 - gate) * baseline + gate * p;
  const y = (p) => 203 - p * 3200;
  const percent = (p) => (100 * p).toFixed(2) + "%";
  const line = (x0, y0, x1, y1, color, width, dash = []) => {
    ctx.beginPath();
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.setLineDash(dash);
    ctx.moveTo(x0, y0);
    ctx.lineTo(x1, y1);
    ctx.stroke();
    ctx.setLineDash([]);
  };

  function draw() {
    const width = canvas.clientWidth || 640;
    const height = 260;
    const density = window.devicePixelRatio || 1;
    if (canvas.width !== Math.round(width * density) || canvas.height !== Math.round(height * density)) {
      canvas.width = Math.round(width * density);
      canvas.height = Math.round(height * density);
    }
    ctx.setTransform(density, 0, 0, density, 0, 0);
    const x = (gate) => 48 + gate * (width - 67);
    const g = Number(slider.value) / 100;
    const before = mix(g, 0.01);
    const after = mix(g, 0.05);
    const gain = Math.log(after / before).toFixed(3);
    weight.textContent = slider.value + "%";
    result.textContent = "Weaker vote " + percent(before) + ". Stronger vote " +
      percent(after) + ". Log-likelihood gain " + gain + " nats.";

    ctx.fillStyle = "#fcfcf8";
    ctx.fillRect(0, 0, width, height);
    ctx.font = "14px system-ui";
    ctx.textBaseline = "middle";
    ctx.textAlign = "right";
    for (const p of [0, 0.02, 0.04, 0.06]) {
      line(x(0), y(p), x(1), y(p), "#d2d9dc", 1);
      ctx.fillStyle = "#334456";
      ctx.fillText((100 * p).toFixed(0) + "%", x(0) - 10, y(p));
    }
    line(x(0), y(0.06), x(0), y(0), "#536575", 1);
    line(x(0), y(baseline), x(1), y(baseline), "#627382", 1.25, [3, 4]);
    line(x(g), y(0.06), x(g), y(0), "#697482", 1.5, [4, 4]);
    const traces = [
      [0.01, before, "#963d22", [7, 4]],
      [0.05, after, "#12665d", []],
    ];
    for (const [branch, observed, color, dash] of traces) {
      line(x(0), y(baseline), x(1), y(branch), color, 3, dash);
      ctx.beginPath();
      ctx.fillStyle = color;
      ctx.arc(x(g), y(observed), 4.5, 0, 2 * Math.PI);
      ctx.fill();
    }
    ctx.textAlign = "left";
    ctx.fillStyle = "#263848";
    ctx.fillText("0% · lexical only", x(0), 224);
    ctx.textAlign = "right";
    ctx.fillText("100% · geometric only", x(1), 224);
    ctx.textAlign = "center";
    ctx.fillText("Geometric gate weight", (x(0) + x(1)) / 2, 247);
  }

  slider.addEventListener("input", draw);
  lab.hidden = false;
  draw();
  new ResizeObserver(draw).observe(canvas);
})();
