(() => {
  "use strict";

  function evaluate(angle) {
    if (!Number.isFinite(angle) || angle < 0 || angle > 180) {
      throw new RangeError("The angle must be between 0 and 180 degrees.");
    }
    const radians = angle * Math.PI / 180;
    const first = [2, 0];
    // Make exact opposition reach the origin instead of displaying trig roundoff.
    const second = angle === 180 ? [-2, 0] : [2 * Math.cos(radians), 2 * Math.sin(radians)];
    const sum = [first[0] + second[0], first[1] + second[1]];
    const norm = angle === 180 ? 0 : angle === 120 ? 2 : 4 * Math.cos(radians / 2);
    return { first, second, sum, norm, energy: 8, weakerNorm: 2 };
  }

  function arrow(context, from, to, color, weight, dash = []) {
    const dx = to[0] - from[0];
    const dy = to[1] - from[1];
    const distance = Math.hypot(dx, dy);
    if (distance === 0) return;
    const angle = Math.atan2(dy, dx);
    const size = Math.min(13, distance * .4);
    context.lineWidth = weight;
    context.strokeStyle = color;
    context.setLineDash(dash);
    context.beginPath();
    context.moveTo(...from);
    context.lineTo(...to);
    context.stroke();
    context.fillStyle = color;
    context.beginPath();
    context.moveTo(...to);
    for (const side of [-.5, .5]) {
      context.lineTo(to[0] - size * Math.cos(angle + side), to[1] - size * Math.sin(angle + side));
    }
    context.closePath();
    context.fill();
  }

  function draw(context, canvas, { first, sum, norm }) {
    const origin = [56, canvas.height - 31];
    const scale = Math.min((canvas.width - origin[0] - 24) / 4, (origin[1] - 20) / 2);
    const pixel = ([x, y]) => [origin[0] + x * scale, origin[1] - y * scale];
    const firstEnd = pixel(first);
    const sumEnd = pixel(sum);

    context.save();
    context.clearRect(0, 0, canvas.width, canvas.height);
    context.strokeStyle = "#435365";
    context.lineWidth = 1;
    context.beginPath();
    context.moveTo(18, origin[1]);
    context.lineTo(canvas.width - 18, origin[1]);
    context.moveTo(origin[0], canvas.height - 15);
    context.lineTo(origin[0], 15);
    context.stroke();

    arrow(context, origin, sumEnd, "#a8e7bd", 9);
    arrow(context, origin, firstEnd, "#7fb6ff", 3);
    arrow(context, firstEnd, sumEnd, "#ffba7b", 3, [7, 5]);
    context.fillStyle = norm === 0 ? "#a8e7bd" : "#dce7f4";
    context.beginPath();
    context.arc(...origin, norm === 0 ? 6 : 3.5, 0, 2 * Math.PI);
    context.fill();
    context.restore();
  }

  function initialize(lab) {
    const interactive = lab.querySelector("[data-head-cancellation-interactive]");
    const slider = interactive.querySelector("#head-cancellation-angle");
    const reading = interactive.querySelector("[data-head-cancellation-angle]");
    const status = interactive.querySelector("[data-head-cancellation-status]");
    const figure = interactive.querySelector("[data-head-cancellation-figure]");
    const canvas = figure.querySelector("canvas");
    const context = canvas.getContext("2d");
    figure.hidden = !context;

    function update() {
      const angle = slider.valueAsNumber;
      const geometry = evaluate(angle);
      const relation = geometry.norm > geometry.weakerNorm ? "greater than"
        : geometry.norm < geometry.weakerNorm ? "less than" : "equal to";
      reading.textContent = `${angle}°`;
      slider.setAttribute("aria-valuetext", `${angle} degrees`);
      status.textContent = `The combined norm is ${geometry.norm.toFixed(2)}, ${relation} the weaker aligned pair’s norm of ${geometry.weakerNorm}.`;
      if (context) draw(context, canvas, geometry);
    }

    slider.addEventListener("input", update);
    update();
    interactive.hidden = false;
  }

  if (typeof document !== "undefined") {
    const lab = document.querySelector("#head-cancellation-lab");
    if (lab) initialize(lab);
  }
  if (typeof module !== "undefined" && module.exports) module.exports = { evaluate };
})();
