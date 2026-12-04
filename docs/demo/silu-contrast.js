(() => {
  "use strict";

  const preactivations = (z, p, q) => [z + p + q, z + p - q, z - p + q, z - p - q];
  const evenSiLU = a => a * Math.tanh(a / 2);

  function normalizedContrast(z, p, q) {
    const [pp, pm, mp, mm] = preactivations(z, p, q).map(evenSiLU);
    return ((pp - pm) - (mp - mm)) / (4 * p * q);
  }

  function signBoundary(p, q) {
    let low = 0;
    // Every contributing preactivation exceeds the local sign change at ~2.40 here.
    let high = p + q + 3;
    for (let step = 0; step < 44; step++) {
      const midpoint = (low + high) / 2;
      if (normalizedContrast(midpoint, p, q) > 0) low = midpoint;
      else high = midpoint;
    }
    return (low + high) / 2;
  }

  function fixed(value, places) {
    return (Math.abs(value) < 0.5 * 10 ** -places ? 0 : value).toFixed(places).replace("-", "−");
  }

  function drawChart(ctx, z, p, q, contrast, boundary, maximumShift) {
    const { canvas } = ctx;
    const { width, height } = canvas.getBoundingClientRect();
    if (width <= 0 || height <= 0) return;
    const scale = window.devicePixelRatio || 1;
    const pixelWidth = Math.round(width * scale);
    const pixelHeight = Math.round(height * scale);
    if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
      canvas.width = pixelWidth;
      canvas.height = pixelHeight;
    }
    ctx.setTransform(pixelWidth / width, 0, 0, pixelHeight / height, 0, 0);
    ctx.clearRect(0, 0, width, height);

    const left = 34;
    const right = width - 17;
    const top = 33;
    const bottom = height - 43;
    const toX = value => left + value * (right - left) / maximumShift;
    const toY = value => top + (1.04 - value) * (bottom - top) / 1.17;
    const blue = "#81ccfc";
    const quadratic = "#f4c291";
    const text = "#e0eaf5";

    function guide(value, color, dash = []) {
      ctx.strokeStyle = color;
      ctx.setLineDash(dash);
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(left, toY(value));
      ctx.lineTo(right, toY(value));
      ctx.stroke();
      ctx.setLineDash([]);
    }

    ctx.font = "13px system-ui, sans-serif";
    ctx.fillStyle = text;
    ctx.textAlign = "left";
    ctx.fillText("Normalized contrast C/(pq)", left, 21);
    ctx.textAlign = "right";
    for (const [tick, color, dash] of [[0, "#91a4bb", []], [0.5, "#394a60", []], [1, quadratic, [6, 4]]]) {
      guide(tick, color, dash);
      ctx.fillText(String(tick), left - 7, toY(tick) + 4);
    }
    ctx.textAlign = "center";
    for (let part = 0; part <= 4; part++) {
      const tick = maximumShift * part / 4;
      ctx.fillText(String(tick), toX(tick), bottom + 16);
    }
    ctx.fillText("Absolute shift |z|", (left + right) / 2, height - 8);

    ctx.strokeStyle = blue;
    ctx.lineWidth = 2.6;
    ctx.beginPath();
    for (let step = 0; step <= 128; step++) {
      const shift = maximumShift * step / 128;
      const x = toX(shift);
      const y = toY(normalizedContrast(shift, p, q));
      if (step === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    ctx.fillStyle = "#0e192c";
    ctx.strokeStyle = blue;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.arc(toX(boundary), toY(0), 3.9, 0, 2 * Math.PI);
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = blue;
    ctx.strokeStyle = "#0e192c";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(toX(z), toY(contrast), 5.1, 0, 2 * Math.PI);
    ctx.fill();
    ctx.stroke();
  }

  function initialize(lab) {
    const pControl = lab.querySelector("#silu-factor-p");
    const qControl = lab.querySelector("#silu-factor-q");
    const zControl = lab.querySelector("#silu-shift");
    const reading = lab.querySelector("#silu-contrast-reading");
    const inputValues = lab.querySelectorAll("[data-silu-value]");
    const cornerValues = lab.querySelectorAll("[data-silu-corner]");
    const canvas = lab.querySelector("#silu-contrast-plot");
    const ctx = canvas.getContext("2d");
    const maximumShift = Number(zControl.max);
    let current;

    function plot() {
      if (ctx) drawChart(ctx, ...current, maximumShift);
    }

    function update() {
      const inputs = { p: Number(pControl.value), q: Number(qControl.value), z: Number(zControl.value) };
      const { z, p, q } = inputs;
      const corners = preactivations(z, p, q);
      const contrast = normalizedContrast(z, p, q);
      const boundary = signBoundary(p, q);
      for (const node of inputValues) node.textContent = fixed(inputs[node.dataset.siluValue], 2);
      for (const node of cornerValues) node.textContent = fixed(corners[Number(node.dataset.siluCorner)], 2);
      const value = contrast !== 0 && Math.abs(contrast) < 0.00005
        ? contrast.toExponential(2).replace("-", "−") : fixed(contrast, 4);
      reading.textContent = `C/(pq) = ${value} at |z| = ${fixed(z, 2)}. The sign changes at |z| ≈ ${fixed(boundary, 3)}.`;
      current = [z, p, q, contrast, boundary];
      plot();
    }

    for (const input of [pControl, qControl, zControl]) input.addEventListener("input", update);
    lab.hidden = false;
    update();
    if (typeof ResizeObserver !== "undefined") new ResizeObserver(plot).observe(canvas);
    else window.addEventListener("resize", plot);
  }

  if (typeof document !== "undefined") {
    const lab = document.getElementById("silu-contrast-lab");
    if (lab) initialize(lab);
  }
  if (typeof module !== "undefined" && module.exports) {
    module.exports = { preactivations, normalizedContrast, signBoundary };
  }
})();
