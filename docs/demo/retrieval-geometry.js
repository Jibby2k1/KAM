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

function retrievalDirectionalVariance(ridgedDiagonal, radians) {
  return Math.cos(radians) ** 2 / ridgedDiagonal[0] + Math.sin(radians) ** 2 / ridgedDiagonal[1];
}

function initializeRetrievalDesign() {
  const direction = document.getElementById("retrieval-design-direction");
  const summary = document.getElementById("retrieval-design-summary");
  const canvas = document.getElementById("retrieval-design-ellipse");
  const ctx = canvas.getContext("2d");
  const designs = [
    { name: "Design A", diagonal: [6, 6], color: "#ffbc95", center: 165 },
    { name: "Design B", diagonal: [2, 10], color: "#81e8c9", center: 475 },
  ];

  function drawDesign(design, radians) {
    const x = design.center;
    const y = 143;
    const radius = 134;
    ctx.lineWidth = 1;
    ctx.strokeStyle = "#476079";
    ctx.beginPath();
    ctx.moveTo(x - 117, y);
    ctx.lineTo(x + 117, y);
    ctx.moveTo(x, y - 111);
    ctx.lineTo(x, y + 89);
    ctx.stroke();
    ctx.fillStyle = "#d7e6f1";
    ctx.font = "15px system-ui";
    ctx.textAlign = "center";
    ctx.fillText(design.name + " · determinant " + design.diagonal[0] * design.diagonal[1], x, 25);
    ctx.fillText("1st", x + 117, y + 20);
    ctx.fillText("2nd", x - 16, y - 91);

    ctx.strokeStyle = design.color;
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.ellipse(x, y, radius / Math.sqrt(design.diagonal[0]), radius / Math.sqrt(design.diagonal[1]),
      0, 0, 2 * Math.PI);
    ctx.stroke();

    const dirX = Math.cos(radians);
    const dirY = -Math.sin(radians);
    const tipX = x + 104 * dirX;
    const tipY = y + 104 * dirY;
    ctx.lineWidth = 2.5;
    ctx.strokeStyle = "#f6fbff";
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(tipX, tipY);
    ctx.lineTo(tipX - 9 * dirX + 5 * dirY, tipY - 9 * dirY - 5 * dirX);
    ctx.moveTo(tipX, tipY);
    ctx.lineTo(tipX - 9 * dirX - 5 * dirY, tipY - 9 * dirY + 5 * dirX);
    ctx.stroke();

    ctx.fillStyle = design.color;
    ctx.fillText("Directional variance " + retrievalDirectionalVariance(design.diagonal, radians).toFixed(3),
      x, 252);
  }

  function render() {
    const radians = Number(direction.value) / 180 * Math.PI;
    const [a, b] = designs.map(design => retrievalDirectionalVariance(design.diagonal, radians));
    const choice = a < b ? "A" : "B";
    summary.textContent = "Directional variance is " + a.toFixed(3) + " for A and " + b.toFixed(3) +
      " for B. " + choice + " gives the more precise comparison at this angle.";
    if (!ctx) return;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    designs.forEach(design => drawDesign(design, radians));
  }

  direction.addEventListener("change", render);
  render();
}

if (typeof document !== "undefined" && document.getElementById("retrieval-design-direction")) {
  initializeRetrievalDesign();
}
