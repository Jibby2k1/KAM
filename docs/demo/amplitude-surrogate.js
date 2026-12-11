(() => {
  const lab = document.querySelector("#amplitude-surrogate");
  if (!lab) return;
  const input = lab.querySelector("input");
  const ctx = lab.querySelector("canvas").getContext("2d");
  const reading = lab.querySelector("output");
  const summary = lab.querySelector("[data-amplitude-summary]");
  const [left, center, right] = [2.44, 1.6, 1.4];
  const probe = 4;
  const slope = (right - left) / (2 * probe);
  const curvature = (right + left - 2 * center) / (probe ** 2);
  const curve = a => center + slope * a + curvature * a * a / 2;
  const best = Math.min(probe, Math.max(-probe, -slope / curvature));

  function render() {
    const amp = Number(input.value);
    reading.textContent = amp.toFixed(2);
    summary.textContent = `The fitted loss is ${curve(amp).toFixed(3)} nats at amplitude ${amp.toFixed(2)}. The curve reaches its minimum at amplitude ${best.toFixed(2)}.`;
    if (!ctx) return;
    const {width, height} = ctx.canvas;
    const theme = getComputedStyle(lab);
    const ink = theme.getPropertyValue("--ink").trim();
    const line = theme.getPropertyValue("--line").trim();
    const accent = theme.getPropertyValue("--accent").trim() || ink;
    const x = a => 55 + (width - 88) * (a + probe) / (2 * probe);
    const y = l => height - 40 - (height - 64) * (l - 1.25) / 1.3;
    ctx.clearRect(0, 0, width, height);
    ctx.font = "14px system-ui";
    ctx.fillStyle = ink;
    ctx.strokeStyle = line;
    ctx.lineWidth = 1;
    for (const k of [1.4, 1.8, 2.2]) {
      ctx.beginPath();
      ctx.moveTo(x(-probe), y(k));
      ctx.lineTo(x(probe), y(k));
      ctx.stroke();
      ctx.textAlign = "right";
      ctx.fillText(k.toFixed(1), x(-probe) - 8, y(k) + 5);
    }
    ctx.textAlign = "center";
    for (const a of [-4, -2, 0, 2, 4]) ctx.fillText(String(a), x(a), height - 20);
    ctx.strokeStyle = accent;
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (let i = 0; i <= 80; i++) {
      const a = -probe + 2 * probe * i / 80;
      if (i === 0) ctx.moveTo(x(a), y(curve(a)));
      else ctx.lineTo(x(a), y(curve(a)));
    }
    ctx.stroke();
    ctx.fillStyle = ink;
    for (const [a, value] of [[-probe,left],[0,center],[probe,right]]) {
      ctx.beginPath();
      ctx.arc(x(a),y(value),4.5,0,2*Math.PI);
      ctx.fill();
    }
    ctx.fillStyle = accent;
    ctx.beginPath();
    ctx.arc(x(amp),y(curve(amp)),6.5,0,2*Math.PI);
    ctx.fill();
  }

  lab.addEventListener("input", render);
  document.querySelector("#theme")?.addEventListener("change", render);
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", render);
  render();
})();
