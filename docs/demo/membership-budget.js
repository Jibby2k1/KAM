(() => {
  const lab = document.querySelector("#membership-budget-lab");
  if (!lab) return;
  const base = lab.querySelector("[data-member-input]");
  const budget = lab.querySelector("[data-loss-input]");
  const percentage = value => `${(100 * value).toFixed(1)}%`;

  const render = () => {
    const b = Number(base.value);
    const epsilon = Number(budget.value);
    const retained = Math.exp(-epsilon);
    const upper = b + (1 - b) * (-Math.expm1(-epsilon));
    lab.querySelector("[data-base-membership]").textContent = percentage(b);
    lab.querySelector("[data-loss-budget]").textContent = epsilon.toFixed(2);
    lab.querySelector("[data-membership-ceiling]").textContent = percentage(upper);
    lab.querySelector("[data-miss-floor]").textContent = percentage(.10 * retained);
  };

  base.addEventListener("input", render);
  budget.addEventListener("input", render);
  render();
  lab.hidden = false;
})();
