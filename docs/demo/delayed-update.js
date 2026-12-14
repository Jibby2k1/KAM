(() => {
 const get = id => document.getElementById('du-'+id)
 const scores = {"0": {"raw": [0.0, 0.0], "within": [0.0, 0.0], "binary": [0.0, 0.0], "own": [0.0, 0.0]}, "1": {"raw": [1.4470874485894873, 1.4470874485894873], "within": [3.6281905030546473, 3.6281905030546473], "binary": [-2.1811030544651695, -2.1811030544651695], "own": [2.968443095499032, 2.968443095499032]}, "2": {"raw": [1.2651885107206804, 0.6817737796968477], "within": [4.458891018568246, 1.854011337126678], "binary": [-3.1937025078475796, -1.1722375574298403], "own": [3.4454851728120084, 1.5310595368162485]}, "4": {"raw": [0.6314777021624747, 0.07718242380940915], "within": [2.0726271431590417, -0.901336137297889], "binary": [-1.4411494409965604, 0.9785185611072841], "own": [1.7446839127683467, -0.4437909326983256]}, "8": {"raw": [-0.17656976632107355, 0.3429046786742388], "within": [-0.3678120597746091, 0.42530419826341154], "binary": [0.19124229345350952, -0.0823995195891889], "own": [0.009325408359813103, 0.4404454340354839]}}
 function trace(){
  const b = +get('beta').value/100, d = +get('decay').value/100
  get('b').textContent = get('beta').value+'%'
  get('d').textContent = get('decay').value+'%'
  const m=[.9], w=[0]
  for(let k=1;k<=40;k++){
    m.push(b*m[k-1])
    w.push((1-d)*w[k-1]-m[k])
  }
  const bound=Math.max(1,Math.ceil(-Math.min(...w)))
  get('bottom').textContent='−'+bound
  const line=(a,scale)=>a.map((v,k)=>(k?'L':'M')+(80+545*k/40)+' '+(73-scale*v)).join(' ')
  get('w').setAttribute('d',line(w,192/bound))
  get('m').setAttribute('d',line(m,24))
  get('result').textContent='After 40 steps the gradient averages differ by '+m[40].toFixed(4)+' and the weights differ by '+w[40].toFixed(4)+'.'
 }
 function measured(){
  const [a,p]=scores[get('lag').value][get('measure').value]
  get('observed').textContent='The optimizer transplant saved '+a.toFixed(3)+' millinats per target. Copying the weights alone saved '+p.toFixed(3)+'. Their difference was '+(a-p).toFixed(3)+'.'
 }
 for(const key of ['beta','decay'])get(key).addEventListener('input',trace)
 for(const key of ['measure','lag'])get(key).addEventListener('change',measured)
 trace()
 measured()
})()
