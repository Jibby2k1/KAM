(() => {
  const lab = document.getElementById("joint-reliability-lab");
  if (!lab) return;

  const agreement = lab.querySelector('input[name="agreement"]');
  const audit = lab.querySelector('input[name="audit"]');
  const agreementOutput = lab.querySelector("[data-agreement]");
  const auditOutput = lab.querySelector("[data-audit]");
  const truthOutput = lab.querySelector("[data-joint]");
  const format = new Intl.NumberFormat("en", { style: "percent", maximumFractionDigits: 1 });

  function render() {
    const probabilityAgreement = Number(agreement.value) / 100;
    const probabilityPositiveOrientation = Number(audit.value) / 100;
    const probabilityTruth = probabilityAgreement * probabilityPositiveOrientation
      + (1 - probabilityAgreement) * (1 - probabilityPositiveOrientation);
    agreementOutput.value = format.format(probabilityAgreement);
    auditOutput.value = format.format(probabilityPositiveOrientation);
    truthOutput.textContent = format.format(probabilityTruth);
  }

  agreement.addEventListener("input", render);
  audit.addEventListener("input", render);
  render();
  lab.hidden = false;
})();
