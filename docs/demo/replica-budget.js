(() => {
  "use strict";

  const sources = [
    {name: "Target", mass: 2.5},
    {name: "Foil", mass: 1},
    {name: "Background 1", mass: .5},
    {name: "Background 2", mass: .25},
    {name: "Background 3", mass: .125},
  ];
  const policies = ["slot", "sum", "mean"];

  function read(candidates) {
    const selected = candidates.slice().sort((a, b) => b.mass - a.mass).slice(0, 4);
    const massBySource = new Map(sources.map(({name}) => [name, 0]));
    let totalMass = 0;
    for (const {name, mass} of selected) {
      massBySource.set(name, massBySource.get(name) + mass);
      totalMass += mass;
    }
    const weights = Object.fromEntries([...massBySource].map(([name, mass]) => [name, mass / totalMass]));
    const largestMass = Math.max(...massBySource.values());
    const winners = [...massBySource].filter(([, mass]) => mass === largestMass);
    return {weights, winner: winners.length === 1 ? winners[0][0] : "Tie", selected};
  }

  function replicaReadouts(copies) {
    if (!Number.isInteger(copies) || copies < 1 || copies > 6) {
      throw new RangeError("Foil copies must be an integer from 1 through 6.");
    }
    const [target, foil, ...background] = sources;
    const slot = read([target, ...Array(copies).fill(foil), ...background]);
    const sum = read([target, {...foil, mass: copies * foil.mass}, ...background]);
    const mean = read(sources);
    const targetWeight = slot.weights.Target;
    return {slot, sum, mean, slotGradient: targetWeight * (1 - targetWeight),
      retainedFoilSlots: slot.selected.filter(({name}) => name === foil.name).length};
  }

  function statusText(copies, result) {
    const winner = name => result[name].winner.toLowerCase();
    const prefix = `At ${copies} foil ${copies === 1 ? "copy" : "copies"}, `;
    const verdict = winner("slot") === winner("sum") && winner("sum") === winner("mean")
      ? `all three policies favor the ${winner("mean")}.`
      : `physical slots and distinct sum favor the ${winner("slot")}. Distinct mean favors the ${winner("mean")}.`;
    const slots = result.retainedFoilSlots;
    return `${prefix}${verdict} Physical top four keeps ${slots} foil ${slots === 1 ? "slot" : "slots"}.`;
  }

  function mount(lab) {
    const input = lab.querySelector("#replica-copy-count");
    const controls = lab.querySelector("[data-replica-controls]");
    const count = lab.querySelector("[data-replica-count]");
    const status = lab.querySelector("[data-replica-status]");
    const gradient = lab.querySelector("[data-replica-gradient]");
    const cells = policies.map(policy => {
      const row = lab.querySelector(`[data-replica-policy="${policy}"]`);
      return [row.querySelector("[data-replica-target]"), row.querySelector("[data-replica-foil]"),
        row.querySelector("[data-replica-winner]")];
    });
    const percent = weight => `${(100 * weight).toFixed(1)}%`;
    function render() {
      const copies = Number(input.value);
      const result = replicaReadouts(copies);
      count.textContent = String(copies);
      cells.forEach(([target, foil, winner], index) => {
        const policy = result[policies[index]];
        target.textContent = percent(policy.weights.Target);
        foil.textContent = percent(policy.weights.Foil);
        winner.textContent = policy.winner;
      });
      gradient.textContent = result.slotGradient.toFixed(3);
      status.textContent = statusText(copies, result);
    }
    input.addEventListener("input", render);
    render();
    controls.hidden = false;
  }

  if (typeof module === "object" && module.exports) module.exports = {replicaReadouts, statusText};
  if (typeof document !== "undefined") {
    const lab = document.querySelector("[data-replica-budget]");
    if (lab) mount(lab);
  }
})();
