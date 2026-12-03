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

function retrievalPairOutcomes(size, swap) {
  let interleavings = 1;
  for (let i = 1; i <= size; i++) interleavings *= (size + i) / i;
  const total = 2 * size ** 2;
  return { total, correct: total - Number(swap), randomDenominator: Math.round(interleavings) ** 2 };
}

function initializeRetrievalStrictPairs() {
  const sizeSelector = document.getElementById("retrieval-pair-size");
  const swap = document.getElementById("retrieval-pair-swap");
  const summary = document.getElementById("retrieval-pair-summary");
  const canvas = document.getElementById("retrieval-pair-matrices");
  const ctx = canvas.getContext("2d");
  function render() {
    const size = Number(sizeSelector.value);
    const { total, correct, randomDenominator } = retrievalPairOutcomes(size, swap.checked);
    const fraction = (100 * correct / total).toFixed(1).replace(/\.0$/, "");
    const strict = correct === total ? "passes" : "fails";
    summary.textContent = correct + " of " + total + " directed comparisons are correct (" + fraction +
      "%). The strict twin " + strict + ". Independent random orders would pass with probability 1/" + randomDenominator + ".";
    canvas.setAttribute("aria-label", "Two comparison grids with " + correct + " correct comparisons out of " + total);
    if (!ctx) return;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    const side = Math.min(36, 134 / size);
    for (let direction = 0; direction < 2; direction++) {
      const center = direction === 0 ? 174 : 466;
      ctx.fillStyle = "#d7e6f1";
      ctx.font = "18px system-ui";
      ctx.fillText(direction === 0 ? "Question A" : "Question B", center, 25);
      for (let row = 0; row < size; row++) {
        for (let col = 0; col < size; col++) {
          const left = center - size * side / 2 + col * side;
          const top = 117 - size * side / 2 + row * side;
          const wrong = swap.checked && direction === 0 && row === size - 1 && col === 0;
          ctx.fillStyle = wrong ? "#8f472f" : "#295952";
          ctx.fillRect(left + 1, top + 1, side - 2, side - 2);
          ctx.fillStyle = wrong ? "#ffd2b8" : "#a4f3dc";
          ctx.font = "19px system-ui";
          ctx.fillText(wrong ? "×" : "✓", left + side / 2, top + side / 2);
        }
      }
    }
  }
  sizeSelector.addEventListener("change", render);
  swap.addEventListener("change", render);
  render();
}

if (typeof document !== "undefined" && document.getElementById("retrieval-pair-size")) {
  initializeRetrievalStrictPairs();
}

function initializeRetrievalSharedBias() {
  const example = document.getElementById("retrieval-bias-example");
  const offset = document.getElementById("retrieval-bias-offset");
  const offsetValue = document.getElementById("retrieval-bias-offset-value");
  const firstMargin = document.getElementById("retrieval-bias-first");
  const secondMargin = document.getElementById("retrieval-bias-second");
  const summary = document.getElementById("retrieval-bias-summary");
  const examples = { repair: [-1, 3], tie: [-2, 2], blocked: [-3, 1] };
  const signed = value => value > 0 ? "+" + value : String(value).replace("-", "−");

  function render() {
    const [first, second] = examples[example.value];
    const change = Number(offset.value);
    const a = first + change;
    const b = second - change;
    const strict = a > 0 && b > 0 ? "passes" : "fails";
    offsetValue.textContent = signed(change);
    firstMargin.textContent = signed(a);
    secondMargin.textContent = signed(b);
    summary.textContent = "The strict pair " + strict + ". The sum is " + signed(first + second) +
      ". Offset " + signed((second - first) / 2) + " gives the best minimum margin of " +
      signed((first + second) / 2) + ".";
  }

  example.addEventListener("change", render);
  offset.addEventListener("input", render);
  render();
}

if (typeof document !== "undefined" && document.getElementById("retrieval-bias-example")) {
  initializeRetrievalSharedBias();
}

function retrievalFieldOutcomes(needsSecond) {
  const directions = [[1, 3], [3, 1]];
  const thresholds = [[0, 2], [2, 0]];
  return directions.flatMap(gaps => thresholds.map(limits =>
    gaps[0] > limits[0] && (!needsSecond || gaps[1] > limits[1])));
}

function initializeRetrievalScoreFields() {
  const second = document.getElementById("retrieval-fields-extra");
  const result = ["00", "01", "10", "11"].map(cell => document.getElementById("retrieval-fields-" + cell));
  const summary = document.getElementById("retrieval-fields-summary");

  function render() {
    const passes = retrievalFieldOutcomes(second.checked);
    result.forEach((cell, index) => { cell.textContent = passes[index] ? "Pass" : "Fail"; });
    const [a, b, c, d] = passes.map(Number);
    const interaction = a + d - b - c;
    summary.textContent = (second.checked ? "Both original combinations pass. Both mixed combinations fail." :
      "One comparison has three passes.") + " Its interaction is +" + interaction + ".";
  }

  second.addEventListener("change", render);
  render();
}

if (typeof document !== "undefined" && document.getElementById("retrieval-fields-extra")) {
  initializeRetrievalScoreFields();
}

function retrievalGaugeExample(exponent) {
  const queryTangent = 2 ** exponent;
  const keySlopes = [0, 1, 1].map(value => value / queryTangent);
  const scoreSlopes = keySlopes.map(slope => slope * queryTangent);
  const mean = scoreSlopes.reduce((sum, value) => sum + value, 0) / scoreSlopes.length;
  const fisher = scoreSlopes.reduce((sum, value) => sum + (value - mean) ** 2, 0) / scoreSlopes.length;
  return { queryTangent, scoreSlopes, fisher };
}

function initializeRetrievalGauge() {
  const stretch = document.getElementById("gauge-stretch");
  const scale = document.getElementById("gauge-scale");
  const query = document.getElementById("gauge-query");
  const key = document.getElementById("gauge-key");
  const score = document.getElementById("gauge-score");
  const fisher = document.getElementById("gauge-fisher");

  function render() {
    const { queryTangent, scoreSlopes, fisher: curvature } = retrievalGaugeExample(Number(stretch.value));
    scale.textContent = "×" + queryTangent;
    query.textContent = String(queryTangent ** 2);
    key.textContent = queryTangent === 1 ? "1" : "1/" + queryTangent;
    score.textContent = "(" + scoreSlopes.join(", ") + ")";
    fisher.textContent = "2/9 ≈ " + curvature.toFixed(3);
  }

  stretch.addEventListener("input", render);
  render();
}

if (typeof document !== "undefined" && document.getElementById("gauge-stretch")) {
  initializeRetrievalGauge();
}

function retrievalJointRankBound(width, offWeight) {
  const offCount = width * (width - 1);
  const jointOptimumSq = width + offCount / offWeight;
  const rankOneBoundSq = Math.min(jointOptimumSq, 1 + offCount / (offWeight - 1));
  return Math.sqrt(rankOneBoundSq / jointOptimumSq);
}

function initializeRetrievalJointRank(lab) {
  const width = document.getElementById("joint-rank-width");
  const weight = document.getElementById("joint-rank-weight");
  const weightLabel = document.getElementById("joint-rank-weight-label");
  const bound = document.getElementById("joint-rank-bound");

  function render() {
    const offWeight = 1 + 2 ** Number(weight.value);
    const ratio = retrievalJointRankBound(Number(width.value), offWeight);
    weightLabel.textContent = String(offWeight);
    bound.textContent = "At most " + (100 * ratio).toFixed(1) + "%";
  }

  width.addEventListener("change", render);
  weight.addEventListener("input", render);
  render();
  lab.hidden = false;
}

if (typeof document !== "undefined" && document.getElementById("joint-rank-lab")) {
  initializeRetrievalJointRank(document.getElementById("joint-rank-lab"));
}

function fieldAssignmentExample(reversed, symmetric, bothExposed) {
  const rowQuery = reversed ? 1 : 0;
  const columnQuery = reversed ? 0 : 1;
  const scores = [];
  const match = (query, key) => query === key && (bothExposed || query !== 1) ? 2 : 0;

  for (let row = 0; row < 3; row += 1) {
    for (let column = 0; column < 3; column += 1) {
      const ordered = match(rowQuery, row) + match(columnQuery, column);
      const exchanged = match(rowQuery, column) + match(columnQuery, row);
      scores.push(symmetric ? (ordered + exchanged) / 2 : ordered);
    }
  }

  return {
    scores,
    target: 3 * rowQuery + columnQuery,
    reciprocal: 3 * columnQuery + rowQuery,
    maximum: Math.max(...scores),
  };
}

function initializeFieldAssignment(lab) {
  const reversed = document.getElementById("field-binding-query");
  const symmetric = document.getElementById("field-binding-symmetric");
  const exposed = document.getElementById("field-binding-exposed");
  const summary = document.getElementById("field-binding-summary");
  const cells = Array.from(lab.querySelectorAll("[data-binding-cell]"));

  function render() {
    const result = fieldAssignmentExample(reversed.checked, symmetric.checked, exposed.checked);
    const topCount = result.scores.filter(score => score === result.maximum).length;
    cells.forEach((cell, index) => {
      const top = result.scores[index] === result.maximum;
      const marks = [index === result.target ? "target" : "", top ? "top" : ""].filter(Boolean);
      cell.textContent = [result.scores[index], ...marks].join(" · ");
      cell.classList.toggle("winner", top);
    });
    const target = result.scores[result.target];
    const reciprocal = result.scores[result.reciprocal];
    const order = target === reciprocal ? "ties" : "beats";
    const finish = target < result.maximum ? "A different cell ranks higher."
      : topCount === 1 ? "The target is uniquely first." : "The target shares first place among " + topCount + " cells.";
    summary.textContent = "The target " + order + " its transposed rival. " + finish;
  }

  [reversed, symmetric, exposed].forEach(input => input.addEventListener("change", render));
  render();
  lab.hidden = false;
}

if (typeof document !== "undefined" && document.getElementById("field-binding-lab")) {
  initializeFieldAssignment(document.getElementById("field-binding-lab"));
}

function retrievalCapUpper(horizontal, vertical, threshold) {
  if (horizontal >= threshold) return 1;
  return horizontal * threshold + Math.abs(vertical) * Math.sqrt(1 - threshold ** 2);
}

function retrievalCapMargins(threshold, radians) {
  const horizontal = Math.cos(radians);
  const vertical = Math.sin(radians);
  return [
    -0.5 - retrievalCapUpper(-horizontal, -vertical, threshold),
    -0.5 + retrievalCapUpper(horizontal, vertical, threshold),
  ];
}

function initializeOptimizationCap(lab) {
  const cut = document.getElementById("optimization-cut");
  const angle = document.getElementById("optimization-angle");
  const cutValue = document.getElementById("optimization-cut-value");
  const angleValue = document.getElementById("optimization-angle-value");
  const result = document.getElementById("optimization-cap-result");
  const canvas = document.getElementById("optimization-cap-canvas");
  const ctx = canvas.getContext("2d");

  function line(x1, y1, x2, y2, color, width) {
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();
  }

  function draw(threshold, radians, lower, upper) {
    const centerX = 165;
    const centerY = 144;
    const radius = 98;
    const cutX = centerX + radius * threshold;
    const drawBall = () => {
      ctx.beginPath();
      ctx.arc(centerX, centerY, radius, 0, Math.PI * 2);
    };
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = "#d7e6f1";
    ctx.font = "16px system-ui";
    ctx.textAlign = "center";
    ctx.fillText("Feasible weights", centerX, 25);
    ctx.fillText("Held margin", 457, 25);

    drawBall();
    ctx.fillStyle = "#182941";
    ctx.fill();
    ctx.save();
    ctx.clip();
    ctx.fillStyle = "#296a65";
    ctx.fillRect(cutX, centerY - radius, radius * (1 - threshold), 2 * radius);
    ctx.restore();
    drawBall();
    ctx.lineWidth = 2;
    ctx.strokeStyle = "#7389a6";
    ctx.stroke();
    const edgeHeight = radius * Math.sqrt(1 - threshold ** 2);
    line(cutX, centerY - edgeHeight, cutX, centerY + edgeHeight, "#81e8c9", 2);

    const dx = Math.cos(radians);
    const dy = -Math.sin(radians);
    const tipX = centerX + radius * 0.77 * dx;
    const tipY = centerY + radius * 0.77 * dy;
    line(centerX, centerY, tipX, tipY, "#ffbc95", 3);
    line(tipX, tipY, tipX - 11 * dx + 5 * dy, tipY - 11 * dy - 5 * dx, "#ffbc95", 3);
    line(tipX, tipY, tipX - 11 * dx - 5 * dy, tipY - 11 * dy + 5 * dx, "#ffbc95", 3);

    const scoreX = value => 324 + (value + 1.5) * 132;
    line(scoreX(-1.5), 164, scoreX(0.5), 164, "#7389a6", 3);
    line(scoreX(0), 81, scoreX(0), 179, "#ffbc95", 1);
    line(scoreX(lower), 124, scoreX(upper), 124, "#81e8c9", 5);
    for (const point of [lower, upper]) {
      ctx.fillStyle = "#81e8c9";
      ctx.beginPath();
      ctx.arc(scoreX(point), 124, 5, 0, 2 * Math.PI);
      ctx.fill();
    }
    ctx.fillStyle = "#d7e6f1";
    ctx.font = "15px system-ui";
    for (const [value, label] of [[-1.5, "−1.5"], [0, "0"], [0.5, "+0.5"]]) {
      ctx.fillText(label, scoreX(value), 195);
    }
    ctx.fillStyle = "#81e8c9";
    ctx.fillText("Cap after using the training tangent", 457, 239);
    ctx.fillStyle = "#a7bbce";
    ctx.fillText("Disk before using the training tangent", 457, 261);
  }

  function render() {
    const threshold = Number(cut.value) / 100;
    const degrees = Number(angle.value);
    const radians = degrees * Math.PI / 180;
    const [lower, upper] = retrievalCapMargins(threshold, radians)
      .map(value => Math.abs(value) < 1e-12 ? 0 : value);
    cutValue.value = threshold.toFixed(2);
    angleValue.value = degrees + "°";
    const rankMessage = lower > 0 ? "The target beats its rival at every feasible minimizer."
      : upper < 0 ? "The rival beats the target at every feasible minimizer."
      : "The interval includes a tie. The cut alone cannot certify a strict order.";
    result.textContent = "The held margin is in [" + lower.toFixed(2) + ", " + upper.toFixed(2) + "]. " + rankMessage;
    if (ctx) draw(threshold, radians, lower, upper);
  }

  [cut, angle].forEach(input => input.addEventListener("input", render));
  render();
  lab.hidden = false;
}

if (typeof document !== "undefined" && document.getElementById("optimization-cap-lab")) {
  initializeOptimizationCap(document.getElementById("optimization-cap-lab"));
}

function rivalCurvatureFit(curvature, radius) {
  const [a, b, c] = curvature === "rotated" ? [52 / 25, 36 / 25, 73 / 25] : [1, 0, 4];
  function solve(multiplier) {
    const d = (a + multiplier) * (c + multiplier) - b * b;
    return [(2 * (c + multiplier) - b) / d, (a + multiplier - 2 * b) / d];
  }

  const interior = solve(0);
  if (Math.hypot(...interior) <= radius) return { point: interior, bound: false };

  let lower = 0;
  let upper = Math.sqrt(5) / radius;
  for (let step = 0; step < 48; step++) {
    const midpoint = (lower + upper) / 2;
    if (Math.hypot(...solve(midpoint)) > radius) lower = midpoint;
    else upper = midpoint;
  }
  return { point: solve(upper), bound: true };
}

function initializeRivalCurvature(lab) {
  const choice = lab.querySelector("#rival-curvature-orientation");
  const radiusInput = lab.querySelector("#rival-curvature-radius");
  const radiusValue = lab.querySelector("#rival-curvature-radius-value");
  const result = lab.querySelector("#rival-curvature-result");
  const canvas = lab.querySelector("canvas");
  const ctx = canvas.getContext("2d");

  function draw(radius, point) {
    if (!ctx) return;
    const cx = 237;
    const cy = 128;
    const scale = 66;
    const [x, y] = point;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.beginPath();
    ctx.arc(cx, cy, scale * radius, 0, 2 * Math.PI);
    ctx.fillStyle = "#263b53";
    ctx.fill();
    ctx.strokeStyle = "#8399af";
    ctx.lineWidth = 1.4;
    ctx.stroke();

    function line(ex, ey, color, width, bx = cx, by = cy) {
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.beginPath();
      ctx.moveTo(bx, by);
      ctx.lineTo(ex, ey);
      ctx.stroke();
    }

    line(350, cy, "#97a9be", 1.5, 108, cy);
    line(cx, 16, "#97a9be", 1.5, cx, 240);
    line(cx + 2 * scale, cy - scale, "#a8c0d6", 2);
    line(cx + x * scale, cy - y * scale, "#81e8c9", 3.5);
    ctx.beginPath();
    ctx.arc(cx + x * scale, cy - y * scale, 4.5, 0, 2 * Math.PI);
    ctx.fillStyle = "#81e8c9";
    ctx.fill();

    ctx.font = "15px system-ui";
    ctx.fillStyle = "#a8c0d6";
    ctx.fillText("Initial descent", cx + 2 * scale + 8, cy - scale + 4);
    ctx.fillStyle = "#81e8c9";
    const fittedLabelY = y >= 0 ? cy + 18 : cy - y * scale + 5;
    ctx.fillText("Fitted weight", cx + Math.max(x, 0) * scale + 10, fittedLabelY);
    ctx.fillStyle = "#d7e6f1";
    ctx.fillText("Tie at height zero", 360, cy - 6);
    ctx.fillStyle = "#a8c0d6";
    ctx.fillText("Feasible weight disk", 16, 232);
  }

  function render() {
    const radius = Number(radiusInput.value) / 100;
    const fit = rivalCurvatureFit(choice.value, radius);
    const [x, y] = fit.point;
    radiusValue.value = radius.toFixed(2);
    const margin = Math.abs(y) < 0.0005 ? 0 : y;
    const ranking = margin > 0 ? "The target wins." : margin < 0 ? "The rival wins." : "The two scores tie.";
    result.textContent = "Fitted margin " + (margin > 0 ? "+" : "") + margin.toFixed(3) + ". " +
      ranking + " The optimum lies " + (fit.bound ? "on the disk boundary." : "inside the disk.");
    draw(radius, [x, y]);
  }

  choice.addEventListener("change", render);
  radiusInput.addEventListener("input", render);
  render();
  lab.hidden = false;
}

if (typeof document !== "undefined" && document.getElementById("rival-curvature-lab")) {
  initializeRivalCurvature(document.getElementById("rival-curvature-lab"));
}
