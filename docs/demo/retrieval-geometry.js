"use strict";

function retrievalFrontierAccuracy(coverage, reveal) {
  const groups = reveal ? [[0.7, 1], [0.3, 0.75]] : [[0.4, 1], [0.3, 0.75], [0.3, 0.5]];
  let available = coverage;
  let correct = 0;
  for (const [mass, purity] of groups) {
    const accepted = Math.min(mass, available);
    correct += accepted * purity;
    available -= accepted;
  }
  return coverage > 0 ? correct / coverage : 1;
}

function initializeRetrievalCoverage() {
  const slider = document.getElementById("retrieval-coverage");
  const reveal = document.getElementById("retrieval-reveal");
  const summary = document.getElementById("retrieval-frontier-summary");
  const canvas = document.getElementById("retrieval-frontier");
  const ctx = canvas.getContext("2d");
  const left = 55;
  const right = 611;
  const upper = 28;
  const bottom = 246;
  const toX = fraction => left + fraction * (right - left);
  const toY = risk => bottom - risk / 0.25 * (bottom - upper);

  function drawCurve(hasCue, color, active) {
    ctx.beginPath();
    for (let step = 0; step <= 100; step++) {
      const coverage = step / 100;
      const risk = 1 - retrievalFrontierAccuracy(coverage, hasCue);
      if (step === 0) ctx.moveTo(toX(coverage), toY(risk));
      else ctx.lineTo(toX(coverage), toY(risk));
    }
    ctx.strokeStyle = color;
    ctx.lineWidth = active ? 3.5 : 2.2;
    ctx.setLineDash(active ? [] : [7, 5]);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  function render() {
    const value = Number(slider.value);
    const coverage = value / 100;
    const accuracy = retrievalFrontierAccuracy(coverage, reveal.checked);
    const risk = 1 - accuracy;
    const color = reveal.checked ? "#81e8c9" : "#ffbc95";
    document.getElementById("retrieval-coverage-value").textContent = value + "%";
    summary.textContent = "At " + value + "% coverage, expected conditional accuracy is " +
      (100 * accuracy).toFixed(1) + "% and error is " + (100 * risk).toFixed(1) + "%.";
    if (!ctx) return;

    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.lineWidth = 1;
    ctx.strokeStyle = "#476079";
    ctx.fillStyle = "#d7e6f1";
    ctx.font = "15px system-ui";
    for (let percent = 0; percent <= 25; percent += 5) {
      const y = toY(percent / 100);
      ctx.beginPath();
      ctx.moveTo(left, y);
      ctx.lineTo(right, y);
      ctx.stroke();
      ctx.fillText(percent + "%", 11, y + 5);
    }
    for (let percent = 0; percent <= 100; percent += 20) {
      const x = toX(percent / 100);
      ctx.fillText(percent + "%", x - 16, 268);
    }
    ctx.fillText("Error among accepted requests", left, 20);
    ctx.fillText("Coverage", 306, 290);
    drawCurve(false, "#ffbc95", !reveal.checked);
    drawCurve(true, "#81e8c9", reveal.checked);
    ctx.beginPath();
    ctx.arc(toX(coverage), toY(risk), 6, 0, Math.PI * 2);
    ctx.fillStyle = color;
    ctx.fill();
    ctx.fillStyle = "#ffbc95";
    ctx.fillText("Original observation", 69, 51);
    ctx.fillStyle = "#81e8c9";
    ctx.fillText("With the extra cue", 69, 74);
  }

  slider.addEventListener("input", render);
  reveal.addEventListener("change", render);
  render();
}

if (typeof document !== "undefined" && document.getElementById("retrieval-coverage")) {
  initializeRetrievalCoverage();
}
