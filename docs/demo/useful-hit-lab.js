(() => {
  const lab = document.querySelector("[data-useful-hit-lab]");
  if (!lab) return;

  const dataset = lab.querySelector("select");
  const multiplier = lab.querySelector("input");
  const amount = lab.querySelector("[data-hit-multiplier]");
  const result = lab.querySelector("[data-hit-result]");
  const canvas = lab.querySelector("canvas");
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  // Width 192, lexical misses with multiple causal occurrences.
  // Rates and vote contributions are from capacity/value-read/summary.json.
  const profiles = {
    native: { gained: 0.19641474020195906, lost: 0.09611969118923845,
      benefit: 0.07518484264519822, cost: 0.07489816240145221 },
    rust: { gained: 0.17834187616955496, lost: 0.1028394760393784,
      benefit: 0.29456781514984265, cost: 0.20077799225953144 },
  };

  const minus = (value) => (value < 0 ? "−" : "+");
  const signed = (value, precision) => minus(value) + Math.abs(value).toFixed(precision);

  function draw() {
    const source = profiles[dataset.value];
    const factor = Number(multiplier.value) / 100;
    const loss = -source.cost * factor;
    const delta = source.benefit + loss;
    amount.textContent = factor.toFixed(2) + "×";
    result.textContent = "Net correct hits " + signed(100 * (source.gained - source.lost), 2)
      + " percentage points. Net changed-hit contribution " + signed(delta, 4)
      + " nats per target. " + (factor === 1 ? "Measured setting." : "Hypothetical setting.");

    const width = canvas.clientWidth || 640;
    const height = 166;
    const density = window.devicePixelRatio || 1;
    const pixelsWide = Math.round(width * density);
    const pixelsHigh = Math.round(height * density);
    if (canvas.width !== pixelsWide || canvas.height !== pixelsHigh) {
      canvas.width = pixelsWide;
      canvas.height = pixelsHigh;
    }
    ctx.setTransform(density, 0, 0, density, 0, 0);
    ctx.fillStyle = "#fcfcf8";
    ctx.fillRect(0, 0, width, height);

    const origin = width / 2;
    const unit = (width - 34) / 0.84;
    ctx.fillStyle = "#c0c9ce";
    ctx.fillRect(origin, 7, 1, 140);
    ctx.font = "13px system-ui";
    ctx.textBaseline = "middle";

    const trace = [
      ["Gained hits", source.benefit, "#146f77"],
      ["Lost hits", loss, "#ab5c3d"],
      ["Net contribution", delta, "#344c62"],
    ];
    for (const [index, [label, value, color]] of trace.entries()) {
      const y = 12 + index * 47;
      const end = origin + value * unit;
      ctx.fillStyle = "#263848";
      ctx.fillText(label + "  " + signed(value, 4), 12, y + 7);
      ctx.fillStyle = color;
      ctx.fillRect(Math.min(origin, end), y + 22, Math.abs(end - origin), 11);
    }
  }

  dataset.addEventListener("change", () => {
    multiplier.value = "100";
    draw();
  });
  multiplier.addEventListener("input", draw);
  lab.hidden = false;
  draw();
  if (typeof ResizeObserver !== "undefined") new ResizeObserver(draw).observe(canvas);
})();
