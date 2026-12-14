(() => {
 const data={"2": {"conditional": [2.6048799527635857, 2.604879681441567, 2.604879681441567], "raw_binary": [-2.02146519733665, -2.021464950417739, -2.021464950417739], "raw": [0.5834147554269199, 0.5834147310238326, 0.5834147310238326], "common": [1.9163029739951856, 1.916302916710892, 1.916302916710892]}, "4": {"conditional": [5.119082610022664, 2.811142027489678, 2.973963280456932], "raw_binary": [-5.538142472093461, -2.305579560405804, -2.4196680021038453], "raw": [-0.41905986207081747, 0.5055624670838608, 0.5542952783530652], "common": [3.0600411260875435, 2.0189018330881123, 2.1506398523733776]}, "8": {"conditional": [7.402284969669336, -0.7060051392602266, -0.7931162580380207], "raw_binary": [-10.76985965589043, 0.23690921764976805, 0.27364181304269847], "raw": [-3.3675746862210993, -0.4690959216104638, -0.5194744449953121], "common": [3.012747711848606, -0.5282710006029807, -0.6036465384337005]}}
 const el=id=>document.getElementById('gf-'+id)
 function update(){
  const v=data[el('lag').value][el('target').value]
  const scale=225/Math.max(...v.map(Math.abs))
  el('bars').innerHTML=v.map((x,k)=>'<rect x="'+(433+Math.min(0,x*scale))+'" y="'+(25+62*k)+'" width="'+Math.abs(x*scale)+'" height="36" rx="4" fill="'+(x<0?'#b34b20':'#16776a')+'"/>').join('')
  el('result').textContent='Millinats saved per target. '+['Replay both','Gradients respond','Both respond'].map((name,i)=>name+' '+v[i].toFixed(3)).join(' · ')
 }
 for(const k of ['lag','target']) el(k).addEventListener('change',update)
 update()
})()
;
(() => {
 const values={"3": [133.55571274327372, 153.89053138141514, 190], "4": [140.40481166307654, 155.02605480709127, 192], "5": [144.1395200290395, 156.69535478076375, 192], "6": [146.50910737283778, 159.10453018477125, 192], "7": [147.53913543444614, 160.88740973408846, 192], "8": [147.85101637143316, 161.3300740516972, 192]}
 const el=id=>document.getElementById('gf-'+id)
 const xy=a=>[325+210*Math.cos(a*Math.PI/180),232-210*Math.sin(a*Math.PI/180)].join(' ')
 function render(){
  const step=el('step').value
  const [a,b,count]=values[step]
  el('step-value').textContent=step
  el('sector').setAttribute('d','M325 232L'+xy(a)+'A210 210 0 0 0 '+xy(b)+'Z')
  el('angle').textContent='Median angle between '+a.toFixed(1)+'° and '+b.toFixed(1)+'°. The lower bound exceeded 120° in '+count+' of 192 cases.'
 }
 el('step').addEventListener('input',render)
 render()
})()
