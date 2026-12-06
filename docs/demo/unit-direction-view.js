(() => {
  const container = document.querySelector("#unit-direction-view");
  if (!container) return;

  const step = container.querySelector("[data-direction-step]");
  const arm = container.querySelector("[data-direction-arm]");
  const kind = container.querySelector("[data-direction-kind]");
  const seed = container.querySelector("[data-direction-seed]");
  const canvas = container.querySelector("canvas");
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const label = container.querySelector("[data-direction-step-label]");
  const metric = container.querySelector("[data-direction-metrics]");
  const percent = value => new Intl.NumberFormat(undefined, {
    style: "percent",
    maximumFractionDigits: 1
  }).format(value);

  function show(data) {
    const frames = data.arms[arm.value][seed.value][kind.value];
    const index = Number(step.value);
    const frame = frames[index];
    const bounds = Math.max(...frames.flatMap(item => item.positions.flat().map(Math.abs)));
    const limit = bounds * 1.12;
    const {width, height} = canvas;
    const span = Math.min(width, height) - 64;
    const scale = span / (2 * limit);
    const x = value => width / 2 + value * scale;
    const y = value => height / 2 - value * scale;

    ctx.clearRect(0, 0, width, height);
    ctx.fillStyle = "#edf3f5";
    ctx.fillRect(x(-limit), y(limit), span, span);
    ctx.strokeStyle = "#97aab5";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x(-limit), y(0));
    ctx.lineTo(x(limit), y(0));
    ctx.moveTo(x(0), y(-limit));
    ctx.lineTo(x(0), y(limit));
    ctx.stroke();
    ctx.fillStyle = "#344959";
    ctx.font = "17px system-ui, sans-serif";
    ctx.fillText("PC 1", x(limit) - 37, y(-limit) + 24);
    ctx.fillText("PC 2", x(-limit), y(limit) - 10);

    const previous = frames[Math.max(0, index - 1)];
    ctx.strokeStyle = "#849cae";
    ctx.lineWidth = 1.3;
    ctx.beginPath();
    for (let i = 0; i < frame.positions.length; i += 7) {
      const [a, b] = previous.positions[i];
      const [c, d] = frame.positions[i];
      ctx.moveTo(x(a), y(b));
      ctx.lineTo(x(c), y(d));
    }
    ctx.stroke();
    ctx.fillStyle = "#146d73";
    for (const [a, b] of frame.positions) {
      ctx.beginPath();
      ctx.arc(x(a), y(b), 3.7, 0, 2 * Math.PI);
      ctx.fill();
    }

    const age = data.steps[index];
    label.value = age.toLocaleString();
    step.setAttribute("aria-valuetext", `${age} optimizer steps`);
    metric.textContent = `Effective dimension ${frame.dimension.toFixed(2)}. Mean unit-vector length ${frame.meanLength.toFixed(2)}. This view preserves ${percent(frame.neighborOverlap)} of the ten nearest neighbors. Distance correlation ${frame.distanceCorrelation.toFixed(3)}.`;
  }

  fetch("media/unit-direction-view.json")
    .then(response => {
      if (!response.ok) throw new Error("Checkpoint data unavailable");
      return response.json();
    })
    .then(data => {
      const update = () => show(data);
      step.max = String(data.steps.length - 1);
      step.value = step.max;
      step.addEventListener("input", update);
      for (const control of [arm, kind, seed]) control.addEventListener("change", update);
      update();
      container.hidden = false;
    })
    .catch(() => { container.hidden = true; });
})();
