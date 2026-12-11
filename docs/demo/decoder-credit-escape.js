(() => {
  const lab = document.querySelector("#decoder-credit-escape");
  if (!lab) return;
  const start = lab.querySelector("[name=start]");
  const memory = lab.querySelector("[name=memory]");
  const startValue = lab.querySelector("[data-start-value]");
  const memoryValue = lab.querySelector("[data-memory-value]");
  const summary = lab.querySelector("[data-credit-summary]");
  const canvas = lab.querySelector("canvas");
  const ctx = canvas.getContext("2d");

  function simulate(initial, mass, floor) {
    let z = initial;
    let updates = 0;
    let sampledBin = -1;
    const points = [[0, 0]];
    while (z < initial + 1) {
      const p = 1 / (1 + Math.exp(-z));
      const responsibility = 0.8 * p / (0.8 * p + mass);
      z += 0.1 * Math.max(floor, responsibility) * (1 - p);
      updates += 1;
      const bin = Math.floor(40 * Math.log10(1 + updates));
      if (bin > sampledBin || z >= initial + 1) {
        points.push([updates, Math.min(1, z - initial)]);
        sampledBin = bin;
      }
    }
    return { updates, points };
  }

  function draw(ordinary, floor) {
    if (!ctx) return;
    const { width, height } = canvas;
    const padding = { left: 46, right: 28, top: 22, bottom: 44 };
    const right = width - padding.right;
    const bottom = height - padding.bottom;
    const span = right - padding.left;
    const upper = Math.log10(1 + ordinary.updates);
    const x = step => padding.left + span * Math.log10(1 + step) / upper;
    const y = gain => bottom - gain * (bottom - padding.top);
    const theme = getComputedStyle(lab);
    const ink = theme.getPropertyValue("--ink");
    const grid = theme.getPropertyValue("--line");
    const dark = lab.ownerDocument.documentElement.dataset.theme === "dark"
      || (lab.ownerDocument.documentElement.dataset.theme !== "light"
        && matchMedia("(prefers-color-scheme: dark)").matches);
    const floorColor = dark ? "#7ce0bd" : "#007960";

    ctx.clearRect(0, 0, width, height);
    ctx.font = "14px system-ui";
    ctx.fillStyle = ink;
    ctx.strokeStyle = grid;
    ctx.lineWidth = 1;
    ctx.textAlign = "right";
    for (const gain of [0, 0.25, 0.5, 0.75, 1]) {
      ctx.beginPath();
      ctx.moveTo(padding.left, y(gain));
      ctx.lineTo(right, y(gain));
      ctx.stroke();
      ctx.fillText(String(gain), padding.left - 8, y(gain) + 5);
    }
    ctx.textAlign = "center";
    const ticks = [0, 9, 99, 999, 9999].filter(step => step < ordinary.updates);
    for (const step of ticks) ctx.fillText(step.toLocaleString(), x(step), bottom + 20);
    ctx.fillText("Updates (log scale)", (right + padding.left) / 2, bottom + 40);

    function plot(points, color, dash) {
      ctx.beginPath();
      ctx.strokeStyle = color;
      ctx.lineWidth = 3;
      ctx.setLineDash(dash);
      points.forEach(([step, gain], i) => {
        if (i === 0) ctx.moveTo(x(step), y(gain));
        else ctx.lineTo(x(step), y(gain));
      });
      ctx.stroke();
      ctx.setLineDash([]);
    }
    plot(ordinary.points, ink, [5, 5]);
    plot(floor.points, floorColor, []);
  }

  function render() {
    const initial = Number(start.value);
    const mass = Number(memory.value);
    const ordinary = simulate(initial, mass, 0);
    const floor = simulate(initial, mass, 0.5);
    startValue.textContent = initial.toFixed(1);
    memoryValue.textContent = mass.toFixed(2);
    summary.textContent = `Updates for a one-unit logit gain. Ordinary (dashed): ${ordinary.updates.toLocaleString()}. With a credit floor (solid): ${floor.updates.toLocaleString()}.`;
    draw(ordinary, floor);
  }

  lab.addEventListener("input", render);
  document.querySelector("#theme")?.addEventListener("change", render);
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", render);
  render();
})();
