(() => {
  const section = document.getElementById('spacing');
  if (!section) return;
  const source = section.querySelector('#spacing-source');
  const edit = section.querySelector('#spacing-edit');
  const score = section.querySelector('#spacing-score');
  const example = section.querySelector('#spacing-example');
  const values = [[-1.9954637967251814, -2.063958614222868, 13.602909758876498, -1.9946331632722556, -2.0112410558722535, -2.0647687722112464, 13.610566630424929, -2.030100961479321, 8.350955002565577, -2.0293195031355067, 3.350287596394323, -1.935162429314306], [-1.5920485634115098, -1.6841872426107256, 14.06589542662661, -1.5906381997322103, -1.6047204806994708, -1.6855396606612676, 14.082575206139424, -1.634126879650423, 8.298272100018114, -1.64210525907748, 4.277924707017779, -1.4979346026129758], [27.8873459182897, 13.923598233669209, 28.276920533438776, 27.929471196040737, 27.8848317647649, 13.877735406866414, 28.278880058919086, 19.791285924920068, 27.8873459182897, 22.10800925194749, 28.276920533438776, 42.83736234577449], [27.76451757838761, 12.385992015351942, 27.999317432930173, 27.795937716019182, 27.762964021444382, 12.34950965700514, 28.0005760911966, 17.76809895792479, 27.76451757838761, 22.487105121293414, 27.999317432930173, 44.03811382832231]];
  const draw = () => {
    const [compact, spaced] = [[1,2],[3,4],[5,6],[7,8],[9,10]][edit.selectedIndex];
    const v = values[source.selectedIndex];
    const display = n => (n > 0 ? '+' : '') + n.toFixed(2);
    score.textContent = 'Compact ' + display(v[compact]) + '  ·  Spaced ' + display(v[spaced]) +
      '  ·  Change ' + display(v[spaced]-v[compact]) + ' millibits per byte';
    example.textContent = ['cat , dog . | fox , owl .','cat , dog . | fox, owl.','cat, dog. | fox , owl .','cat , dog. | fox , owl.','cat, dog . | fox, owl .'][edit.selectedIndex];
  };
  [source, edit].forEach(el => el.addEventListener('change',draw));
  draw();
  section.querySelector('#spacing-controls').hidden = false;
})();
