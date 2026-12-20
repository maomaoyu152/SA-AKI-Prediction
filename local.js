window.scoring=({t,q,dyn,names,units,panel,note,para,table,intro,hint,scores,D})=>{
const id=(a,i)=>a+'-'+i;
const num=(key,label)=>'<label>'+label+'<input id="'+key+'" aria-label="'+label+'" type="number" step="any"></label>';
const sel=(key,label,values)=>'<label>'+label+'<select id="'+key+'"><option value="">—</option>'+values.map((s,i)=>'<option value="'+i+'">'+s+'</option>').join('')+'</select></label>';
const hist=['male','dm','hf','ht','ckd','cirrhosis'],choice=t(['No','Yes'],['无','有']);
const fill=(k,x)=>{q(k).value=x??''};
const rowlabels=t(['Sex','Diabetes','Heart failure','Hypertension','CKD','Cirrhosis'],['性别','糖尿病','心力衰竭','高血压','慢性肾脏病','肝硬化']);
const buttons=t(['Stable SCr','Rising SCr','Missing SCr','Clear'],['肌酐平稳','肌酐上升','肌酐缺失','清空']).map((s,i)=>'<button type="button" id="preset'+i+'">'+s+'</button>').join('');
const state='<div class="inputs">'+num('age',t('Age (18–89)','年龄（18～89岁）'))+num('bmi','BMI (kg/m²)')+hist.map((k,i)=>sel(k,rowlabels[i],i===0?t(['Female','Male'],['女','男']):choice)).join('')+'</div>';
const renal='<div class="inputs">'+num('base',t('Reference SCr (mg/dL)','参考肌酐 (mg/dL)'))+sel('source',t('Reference source','参考值来源'),t(['History 8–365 d','Prior 7 d minimum','First value at 0–6 h'],['既往 8～365 天','此前 7 天最低','入 ICU 后 6 小时内首值']))+num('last',t('Latest SCr (mg/dL)','最近可见肌酐 (mg/dL)'))+num('change',t('ΔSCr vs prior 48 h minimum','比此前48小时最低值的变化量'))+num('lag',t('Hours since sample','距最近采样 (h)'))+num('n48',t('SCr time points in 48 h','近48小时肌酐采样时点数'))+sel('visible1',t('Known stage 1','预测时已知1期'),choice)+'</div>';
const grid=(a)=>table([t('Measurement','测量指标'),1,2,3,4,5,6],dyn.map((k,i)=>[names()[i]+' · '+units[i],...[1,2,3,4,5,6].map(j=>'<input id="'+id(a+k,j)+'" type="number" step="any" style="width:83px" aria-label="'+names()[i]+' '+j+' h '+a+'">')]));
function populate(v){
  q('localform').reset();q('localform').dispatchEvent(new Event('input'));q('uploadstatus').textContent='';
  if(!v)return;
  for(const [k,x] of Object.entries(v.static))fill(k,x);
  for(const [k,x] of Object.entries(v.renal))fill(k,k==='source'?['hist','week','first'].indexOf(x):x);
  ['hourly','counts'].forEach((a,b)=>(v[a]||[]).forEach((r,i)=>Object.entries(r).forEach(([k,val])=>{if(dyn.includes(k))fill(id((b?'c':'h')+k,i+1),val)})));
  for(const [k,x] of Object.entries(v.first||{}))if(q('first'+k))fill('first'+k,x)
}
const val=k=>q(k).value===''?null:+q(k).value;
function data(){
  let o={static:{},renal:{},counts:[],hourly:[],first:{}};
  for(let k of ['age','bmi',...hist])o.static[k]=val(k);
  for(let k of ['base','last','change','lag','n48','visible1'])o.renal[k]=val(k);
  o.renal.source=['hist','week','first'][val('source')];
  for(let i=1;i<=6;i++){let x={},c={};for(let k of dyn){let a=val(id('h'+k,i)),b=val(id('c'+k,i));if(a!==null)x[k]=a;if(b!==null)c[k]=b;}o.hourly.push(x);o.counts.push(c)}
  for(let k of ['l_SCr','l_BUN','v_MAP','l_lactate'])if(val('first'+k)!==null)o.first[k]=val('first'+k);
  return o
}
function csv(){
let lines=['variable,unit,h1,h2,h3,h4,h5,h6,n1,n2,n3,n4,n5,n6,first',...dyn.map((k,i)=>[k,units[i],...new Array(13).fill('')].join(','))];
let a=document.createElement('a');a.href='data:text/csv;charset=utf-8,'+encodeURIComponent(lines.join('\r\n'));a.download='hourly.csv';a.click()
}
function install(){
 if(!q('localform'))return;
 for(let i=0;i<=3;i++)q('preset'+i).onclick=()=>populate(D.cases[i]?.inputs);
 q('template').onclick=csv;
 q('upload').onchange=async e=>{
 try{const file=e.target.files[0];if(!file||file.size>40000)throw Error();
 const ls=(await file.text()).trim().split(/\r?\n/);if(ls.length!==30||ls[0]!=='variable,unit,h1,h2,h3,h4,h5,h6,n1,n2,n3,n4,n5,n6,first')throw Error();
 const rows=ls.slice(1).map((l,i)=>{const c=l.split(',');if(c.length!==15||c[0]!==dyn[i]||c[1]!==units[i]||c.slice(2).some(s=>s&&!/^-?[0-9]+(?:\.[0-9]+)?$/.test(s)))throw Error();return c});
 q('localform').dispatchEvent(new Event('input'));rows.forEach((r,i)=>{for(let j=1;j<=6;j++){fill(id('h'+dyn[i],j),r[j+1]);fill(id('c'+dyn[i],j),r[j+7])}if(q('first'+dyn[i]))fill('first'+dyn[i],r[14])});
 q('uploadstatus').textContent=t('Imported hourly rows only.','已导入逐时数据，请核对静态资料及肌酐。')}catch{q('uploadstatus').textContent=t('Use the unmodified template format.','请按原模板行序和格式填写。')}};
 let nonce=0;
 q('localform').oninput=()=>{nonce++;q('outcome').innerHTML=''};
 q('localform').onsubmit=async e=>{e.preventDefault();const tag=++nonce,el=q('outcome');let v=data();el.textContent=t('Computing…','计算中…');
 try{let r=await fetch('/score',{method:'POST',headers:{'Content-Type':'application/json','X-Study':'local'},body:JSON.stringify(v)});let obj=await r.json();
 if(nonce!==tag)return;
 if(!r.ok){el.textContent=obj.error||t('Check the measured values, age and units.','请核对年龄、变量及其单位，至少有一项动态测量。');return}
 el.innerHTML=scores(obj)+hint(t('Predicted probability by ICU hour 24. Both models underestimated mean risk in the later cohort. No intervention advice.','至入 ICU 第 24 小时的预测概率。两模型均低估后期人群平均风险，不能据此决定临床干预。'))+(v.renal.last==null?note(t('Creatinine unavailable. Underestimation was particularly marked in this group.','无可见肌酐，此类患者风险可能明显低估。')):'');
 el.scrollIntoView({block:'nearest'})}catch{if(nonce!==tag)return;el.textContent=t('Local service unavailable.','请检查本地推理服务。')}};
}
setTimeout(install,0);
return intro(t('Local model comparison','本地双模型预测'),t('For authorized research use. Inputs stay on this computer.','仅限获授权的本地科研使用，输入仅在本机处理。'))+note(t('Only for eligible sepsis stays without severe AKI or KRT by hour 6. Verify eligibility separately. Do not enter identifiers.','仅适用于符合研究纳排条件且第 6 小时前未达重度 AKI 或接受 KRT 的脓毒症患者。请单独核对入组资格，勿录入身份信息。'))+'<form id="localform" autocomplete="off">'+panel(t('Synthetic cases','载入合成病例'),'<div class="group">'+buttons+'</div>'+hint(t('Changing tabs or language resets the form.','切换栏目或语言将清空输入。')))+panel(t('Patient characteristics','静态资料'),state)+panel(t('Kidney function at hour 6','第 6 小时肾功能资料'),renal+hint(t('Use the same admission and values available by hour 6. Leave genuinely missing measurements blank.','以同次住院中第 6 小时前已回报的值为准。缺测留空，不要用零代替。变化量单位 mg/dL。')))+panel(t('Hourly measurements','逐时临床测量'),para(t('Last visible result per hour. Use the later of charting and availability time. First bin [0,1], then (1,2] through (5,6].','每小时录入可见末值，按临床记录与回报较晚者分箱，首小时 [0,1]，后续依次为 (1,2] 至 (5,6]。'))+'<div class="group"><button type="button" id="template">'+t('CSV template','下载逐时 CSV 模板')+'</button><input id="upload" type="file" accept=".csv"><span id="uploadstatus"></span></div>'+grid('h')+'<details><summary>'+t('Multiple measurements within an hour','同一小时多次测量')+'</summary>'+hint(t('Enter counts when different from one. If several values occur in the first observed hour, provide the first value for changes.','未填次数时，有值按一次、空白按零次处理。首次测量所在小时有多次测量且跨小时记录时，补充下方相应首值。'))+grid('c')+'<div class="inputs">'+['l_SCr','l_BUN','v_MAP','l_lactate'].map(k=>num('first'+k,names()[dyn.indexOf(k)]+' '+units[dyn.indexOf(k)])).join('')+'</div></details>')+panel(t('Model outputs','预测结果'),'<button class="primary" type="submit">'+t('Calculate both models','计算两个模型的风险')+'</button><div class="hint" id="outcome" aria-live="polite"></div>')+'</form>'
};

