(() => {
  "use strict";

  const examples = Object.freeze({affine: [.25, 0], exact: [0, .5]});
  const response = (x, y, interaction) => x + y + interaction * x * y;

  function evaluate(defect, interaction) {
    const joint = 1 + defect;
    return {
      joint,
      ideal: interaction,
      closing: (1 + interaction) * defect,
      observed: response(joint, 1, interaction) - response(1, 0, interaction)
        - response(0, 1, interaction) + response(0, 0, interaction),
    };
  }

  function format(value, signed = false) {
    const amount = Math.abs(value).toFixed(4).replace(/0+$/, "").replace(/\.$/, "");
    if (amount === "0") return amount;
    return `${value < 0 ? "−" : signed ? "+" : ""}${amount}`;
  }

  function describe(defect, interaction, terms) {
    const value = format(terms.observed, true);
    if (defect === 0 && interaction === 0) return "Exact addition and an affine reader give zero crossed contrast.";
    if (defect === 0) return `With exact addition, the observed contrast ${value} equals the reader interaction.`;
    if (interaction === 0) return `The affine reader has zero ideal interaction. The displacement produces the full contrast ${value}.`;
    if (interaction === -1) return `The reader has zero slope along the top edge. Moving the point leaves the contrast at ${value}.`;
    return `The observed contrast ${value} is the sum of the ideal interaction and the response to the displaced joint point.`;
  }

  function draw(ctx, joint) {
    const x = value => 144 + 176 * value;
    const y = value => 270 - 152 * value;
    const stroke = (u, v, a, b, color, width = 2, dash = []) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.setLineDash(dash);
      ctx.beginPath();
      ctx.moveTo(u, v);
      ctx.lineTo(a, b);
      ctx.stroke();
      ctx.setLineDash([]);
    };
    const marker = (u, v, color, radius = 6, fill = true) => {
      ctx.beginPath();
      ctx.arc(u, v, radius, 0, 2 * Math.PI);
      if (fill) {
        ctx.fillStyle = color;
        ctx.fill();
      } else {
        ctx.strokeStyle = color;
        ctx.lineWidth = 2;
        ctx.stroke();
      }
    };
    const text = (label, u, v, color = "#d8e6f6") => {
      ctx.font = "24px system-ui, sans-serif";
      ctx.fillStyle = color;
      ctx.textAlign = "center";
      ctx.fillText(label, u, v);
    };

    ctx.clearRect(0, 0, ctx.canvas.width, ctx.canvas.height);
    stroke(x(0), y(0), x(1), y(0), "#829ab7");
    stroke(x(0), y(0), x(0), y(1), "#829ab7");
    stroke(x(0), y(1), x(1), y(1), "#829ab7", 2, [6, 6]);
    stroke(x(1), y(0), x(1), y(1), "#829ab7", 2, [6, 6]);
    if (joint !== 1) {
      stroke(x(1), y(0), x(joint), y(1), "#62e5c5");
      stroke(x(1), y(1), x(joint), y(1), "#62e5c5", 3);
    }
    marker(x(0), y(0), "#d8e6f6");
    marker(x(1), y(0), "#d8e6f6");
    marker(x(0), y(1), "#d8e6f6");
    marker(x(1), y(1), "#d8e6f6", 10, false);
    marker(x(joint), y(1), "#62e5c5", 6);
    text("(0, 0)", x(0), 305);
    text("(1, 0)", x(1), 305);
    text("(0, 1)", x(0), 91);
    text("Ideal (1, 1)", x(1), 91);
    text("Represented", Math.max(76, Math.min(484, x(joint))), 160, "#62e5c5");
  }

  function mount(lab) {
    const defect = lab.querySelector("#crossed-edit-defect");
    const interaction = lab.querySelector("#crossed-edit-interaction");
    const controls = lab.querySelector("[data-crossed-controls]");
    const figure = lab.querySelector("[data-crossed-picture]");
    const ctx = figure.querySelector("canvas").getContext("2d");
    const summary = lab.querySelector("[data-crossed-summary]");
    const position = lab.querySelector("[data-crossed-position]");
    const fields = Object.fromEntries(["ideal", "closing", "observed"].map(name =>
      [name, lab.querySelector(`[data-crossed-term="${name}"]`)]));

    function render() {
      const epsilon = Number(defect.value);
      const kappa = Number(interaction.value);
      const terms = evaluate(epsilon, kappa);
      for (const [name, slider, value] of [["defect", defect, epsilon], ["interaction", interaction, kappa]]) {
        const written = format(value, true);
        lab.querySelector(`[data-crossed-slider="${name}"]`).textContent = written;
        slider.setAttribute("aria-valuetext", written);
      }
      for (const name of Object.keys(fields)) fields[name].textContent = format(terms[name], true);
      position.textContent = `(${format(terms.joint)}, 1)`;
      summary.textContent = `Represented joint point ${position.textContent}. Ideal ${format(terms.ideal, true)}. Closing term ${format(terms.closing, true)}. ${describe(epsilon, kappa, terms)}`;
      if (ctx) draw(ctx, terms.joint);
    }

    if (!ctx) lab.querySelector(".crossed-edit-layout").classList.add("crossed-edit-picture-missing");
    figure.hidden = !ctx;
    controls.hidden = false;
    summary.hidden = false;
    for (const slider of [defect, interaction]) slider.addEventListener("input", render);
    for (const button of lab.querySelectorAll("[data-crossed-example]")) {
      button.addEventListener("click", () => {
        const [epsilon, kappa] = examples[button.dataset.crossedExample];
        defect.value = String(epsilon);
        interaction.value = String(kappa);
        render();
      });
    }
    render();
  }

  if (typeof module === "object" && module.exports) module.exports = {evaluate, format, describe, mount};
  if (typeof document !== "undefined") {
    const lab = document.querySelector("[data-crossed-edit]");
    if (lab) mount(lab);
  }
})();
