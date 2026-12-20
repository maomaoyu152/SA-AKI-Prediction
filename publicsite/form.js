/* No patient fields are bound to Shiny. All form state is in memory. */
(() => {
'use strict';
const digest='f2b542c4d0de3cc3ec03bff7ad466e3b5029b065e2371de1ca1bf1a5eed969cf';
let predictor=null, loadId=0, generation=0;
let memo={}, savedScore=null;
const fields=f=>[...f.querySelectorAll('input[type=number],select')];
function remember(){
 const f=document.getElementById('localform');
 if(f) memo=Object.fromEntries(fields(f).map(el=>[el.id,el.value]));
}
window.keepScoring=remember;
window.scoring=({local,t,q,dyn,names,units,panel,note,para,table,intro,hint,scores,timeline})=>{
 const tag=++generation;
 const id=(a,i)=>a+'-'+i;
 const hist=['male','dm','hf','ht','ckd','cirrhosis'];
 const firstKeys=['l_SCr','l_BUN','v_MAP','l_lactate'];
 const stages=t(['No','Yes'],['否','是']);
 const required='<sup aria-hidden="true"> *</sup>';
 const num=(key,label,needed=false,attrs='step="any"')=>'<label>'+label+(needed?required:'')+'<input type="number" id="'+key+'" aria-label="'+label+'" '+attrs+(needed?' required':'')+'></label>';
 const sel=(k,label,choices)=>'<label>'+label+required+'<select id="'+k+'" required aria-label="'+label+'"><option value="">—</option>'+choices.map((s,i)=>'<option value="'+i+'">'+s+'</option>').join('')+'</select></label>';
 const labels=t(['Sex','Diabetes','Heart failure','Hypertension','Chronic kidney disease','Cirrhosis'],['性别','糖尿病','心力衰竭','高血压','慢性肾脏病','肝硬化']);
 const state='<div class="formgrid">'+num('age',t('Age (years)','年龄（岁）'),true,'step="1" min="18" max="89"')+
 sel('male',labels[0],t(['Female','Male'],['女','男']))+num('bmi','BMI (kg/m²)',false,'min="0.01" max="300" step="any"')+
 hist.slice(1).map((k,i)=>sel(k,labels[i+1],t(['No','Yes'],['无','有']))).join('')+'</div>';
 const renal='<div class="formgrid">'+num('base',t('Baseline SCr (mg/dL)','参考肌酐 (mg/dL)'),true,'min=".1" max="40" step="any"')+
 sel('source',t('Baseline source','参考肌酐来源'),t(['Prior 8–365 days','7-day minimum before ICU','First result in ICU hours 0–6'],['既往 8～365 天','入 ICU 前 7 天最低值','入 ICU 后 6 小时内首值']))+
 sel('visible1',t('Stage 1 AKI at hour 6','第 6 小时已知 AKI 1 期'),stages)+
 num('last',t('Latest SCr (mg/dL)','最近肌酐 (mg/dL)'))+num('lag',t('Hours since sampling','距最近采样时间 (h)'))+
 num('n48',t('Samples in 48 h','近 48 小时肌酐采样次数'),true,'min="0" step="1"')+
 num('change',t('Change from prior 48 h minimum (mg/dL)','较此前 48 小时最低值的变化 (mg/dL)'))+'</div>';
 const grid=(a,indices)=>table([a==='c'?t('Count','测量次数'):t('Variable','指标'),1,2,3,4,5,6].map((x,i)=>i?x+' h':x),
 indices.map(i=>[names()[i]+(a==='h'&&units[i]?' <small>'+units[i]+'</small>':''),...[1,2,3,4,5,6].map(j=>'<input id="'+id(a+dyn[i],j)+'" aria-label="'+names()[i]+' '+j+' h '+t(a==='h'?'value':'count',a==='h'?'数值':'次数')+'" type="number" '+(a==='c'?'min="0" max="3601" step="1"':'step="any"')+'>')]));
 const labs=dyn.map((_,i)=>i).slice(7);
 const header='variable,unit,h1,h2,h3,h4,h5,h6,n1,n2,n3,n4,n5,n6,first';
 const data=()=>{
    const val=k=>q(k).value===''?null:Number(q(k).value);
    let v={static:{},renal:{},counts:[],hourly:[],first:{}};
    for(const k of ['age','bmi',...hist])v.static[k]=val(k);
    for(const k of ['base','last','change','lag','n48','visible1'])v.renal[k]=val(k);
    v.renal.source=['hist','week','first'][val('source')];
    for(let i=1;i<=6;i++){
      const x={},c={};for(const k of dyn){let a=val(id('h'+k,i)),b=val(id('c'+k,i));if(a!==null)x[k]=a;if(b!==null)c[k]=b}
      v.hourly.push(x);v.counts.push(c);
    }
    for(const k of firstKeys)if(val('first'+k)!==null)v.first[k]=val('first'+k);
    return v;
 };
 function download(){
    const lines=[header,...dyn.map((k,i)=>[k,units[i],...Array(13).fill('')].join(','))];
    const a=document.createElement('a');a.href='data:text/csv;charset=utf-8,'+encodeURIComponent(lines.join('\r\n'));a.download='hourly.csv';a.click();
 }
 const waiting=t('Select the authorized model file to calculate risks in this browser.','请先选择获授权的研究模型文件，再计算风险。');
 function connect(){
    const f=q('localform');if(!f||tag!==generation)return;
    for(const el of fields(f))if(memo[el.id]!==undefined)el.value=memo[el.id];
    const result=q('outcome'),msg=q('scoremsg');
    let ticket=0;
    function invalidate(){
       ticket++;savedScore=null;result.replaceChildren();msg.textContent='';
    }
    function status(){
       q('readystate').textContent=local?t('Local models ready','本机模型已就绪'):predictor?t('Model verified','模型已核验'):t('Select model file','选择模型文件');
       q('readystate').classList.toggle('ready',!!(local||predictor));
    }
    function display(){
       if(!savedScore)return;
       result.innerHTML=scores(savedScore)+hint(t('The observed rate in temporal validation was 8.90%. Mean predictions were 6.68% for LightGBM and 7.21% for GRU.','时间验证集实际发生率为 8.90%，LightGBM 与 GRU 平均预测风险分别为 6.68% 和 7.21%。'))+
       (q('last').value===''?note(t('Both models underestimated risk when creatinine was unavailable at hour 6.','两模型均低估了第 6 小时仍无肌酐结果人群的风险。')):'');
    }
    status();display();
    f.oninput=invalidate;
    q('clear').onclick=()=>{fileTicket++;f.reset();memo={};invalidate();q('filemsg').textContent='';q('age').focus()};
    q('template').onclick=download;
    let fileTicket=0;
    q('upload').onchange=async e=>{
       const file=e.target.files[0];if(!file)return;
       const job=++fileTicket;invalidate();
       try{
          if(file.size>40000)throw Error();
          const rows=(await file.text()).trim().split(/\r?\n/);
          if(job!==fileTicket||tag!==generation)return;
          if(rows.length!==30||rows.shift()!==header)throw Error();
          const parsed=rows.map((s,i)=>{
             let r=s.split(',');
             if(r.length!==15||r[0]!==dyn[i]||r[1]!==units[i]||r.slice(2).some(a=>a&&!/^-?(?:\d+(?:\.\d*)?|\.\d+)$/.test(a))||(!firstKeys.includes(dyn[i])&&r[14]))throw Error();
             return r;
          });
          parsed.forEach((r,i)=>{
            for(let j=1;j<=6;j++){q(id('h'+dyn[i],j)).value=r[j+1];q(id('c'+dyn[i],j)).value=r[j+7]}
            if(q('first'+dyn[i]))q('first'+dyn[i]).value=r[14];
          });
          invalidate();q('filemsg').textContent=t('Hourly measurements imported. Check the kidney panel.','逐时数据已导入，请核对肾功能资料。');
       }catch{q('filemsg').textContent=t('Import failed. Original entries preserved. Use the CSV template.','导入失败，原值已保留。请核对 CSV 模板。')}
       e.target.value='';
    };
    if(!local)q('modelFile').onchange=async e=>{
       const file=e.target.files[0];if(!file)return;
       const version=++loadId;predictor=null;invalidate();status();
       q('modelmsg').textContent=t('Verifying…','正在核验…');
       try{
          if(file.size!==883872||!window.crypto?.subtle)throw Error();
          const buf=await file.arrayBuffer();
          const hash=[...new Uint8Array(await crypto.subtle.digest('SHA-256',buf))].map(x=>x.toString(16).padStart(2,'0')).join('');
          if(hash!==digest)throw Error();
          if(version!==loadId||tag!==generation)return;
          predictor=window.AkiEngine.load(new TextDecoder('utf-8',{fatal:true}).decode(buf));
          q('modelmsg').textContent=t('LightGBM and GRU ready.','LightGBM 与 GRU 已就绪。');
       }catch{if(version===loadId&&tag===generation)q('modelmsg').textContent=t('Model verification failed. Check file and secure connection.','模型校验失败，请核对文件和安全连接。')}
       if(version===loadId&&tag===generation)status();e.target.value='';
    };
    f.addEventListener('invalid',e=>{const section=e.target.closest('details');if(section)section.open=true},true);
    // Run without native submission in the network-isolated calculator.
    async function calculate(event){
       event.preventDefault();invalidate();const now=ticket;
       if(!f.reportValidity())return;
       if(!local&&!predictor){msg.textContent=waiting;q('modelFile').focus();q('scoremsg').scrollIntoView({block:'nearest'});return}
       const x=data();
       try{
          let p;
          if(local){
             const r=await fetch('/score',{method:'POST',headers:{'Content-Type':'application/json','X-Study':'local'},body:JSON.stringify(x)});
             const j=await r.json();
             if(!r.ok)throw Error(j.error||t('Check all entries and times.','请核对各项数值与时点。'));
             p=j;
          }else{
             const y=predictor(x);p={lightgbm:y.lightgbm*100,gru:y.gru*100};
          }
          if(ticket!==now||tag!==generation)return;
          savedScore=p;display();result.scrollIntoView({block:'nearest'});
       }catch(err){if(ticket===now&&tag===generation)msg.textContent=err.message;msg.scrollIntoView({block:'nearest'});}
    }
    f.onsubmit=calculate;
    q('calculateEnd').onclick=calculate;
    q('calculateSide').onclick=calculate;
    f.onkeydown=e=>{
       if(e.key==='Enter'&&!e.isComposing&&e.target.type==='number')calculate(e);
    };
 }
 queueMicrotask(connect);
 const step=(i,label,body)=>'<section class="entry"><h2><em>0'+i+'</em>'+label+'</h2>'+body+'</section>';
 const model=local?'':'<label class="pickfile"><span id="readystate"></span><input type="file" accept="application/json,.json" id="modelFile" aria-label="'+t('Select model file','选择模型文件')+'"></label><div class="small" id="modelmsg" role="status">'+t('The model runs in this browser. Select the authorized JSON file once per session.','在浏览器内运行。每次打开页面，选择一次获授权的模型 JSON 文件。')+'</div><details><summary>'+t('Model access','如何取得模型')+'</summary>'+hint(t('Researchers with access to MIMIC-IV and MIMIC-IV-ED can use the GitHub code to reproduce and export the study model. The file must match the study release.','取得 MIMIC-IV 及 MIMIC-IV-ED 数据权限的研究者，可按 GitHub 说明复现并导出模型。网页校验模型版本与文件内容。'))+'<a target="_blank" rel="noopener noreferrer" href="https://github.com/maomaoyu152/SA-AKI-Prediction#interactive-prediction">'+t('Code and instructions','复现代码及使用说明')+' ↗</a></details>';
 return '<div class="hero">'+intro(t('Severe AKI risk in sepsis','脓毒症患者重度急性肾损伤预测'),t('For adults with sepsis who remain in the ICU at six hours without severe AKI or kidney replacement therapy. The models estimate risk through ICU hour 24.','适用于入 ICU 满 6 小时仍在科、尚未发生重度 AKI 且未接受肾脏替代治疗的成年脓毒症患者。预测时段为第 6 小时后至第 24 小时。'))+timeline()+'</div>'+
 '<div class="calculator"><div class="entrybody"><form id="localform" autocomplete="off">'+
 step(1,t('Patient characteristics','基本资料'),state+hint(t('Required fields are marked *. Use prior admission diagnoses for medical history.','星号为必填项。慢性病史依据既往住院诊断填写。')))+
 step(2,t('Kidney function at hour 6','第 6 小时肾功能资料'),renal+hint(t('Use results available at the six-hour mark. If creatinine was unavailable during this admission, leave the latest value, change and interval blank and enter zero samples.','只填截至第 6 小时已回报的结果。若本次住院尚无肌酐结果，最近肌酐、变化量及采样间隔留空，采样次数填 0。'))+
 '<details><summary>'+t('Baseline and timing','参考值和时点的确定')+'</summary>'+hint(t('Use the median of daily outpatient medians on at least two dates 8–365 days before ICU admission. Otherwise use the preceding seven-day minimum, then the first result available in the first six ICU hours. Enter the latest value minus the previous 48-hour minimum.','优先取入 ICU 前 8～365 天至少两个日期的院外肌酐日中位数的中位数。缺少时依次取前 7 天最低值、入 ICU 后 6 小时内首值。变化量为最近一次肌酐减去此前 48 小时最低值。'))+'</details>')+
 step(3,t('Hourly measurements','逐时测量'),para(t('Enter the last result available in each hour. Use the later of measurement and reporting time. Leave unmeasured values blank.','按测量与回报时间中较晚者归入小时区间，填写每小时末次结果。缺测留空。'))+
 '<div class="group"><button type="button" id="template">'+t('CSV template','下载 CSV 模板')+'</button><label class="pickfile">'+t('Import hourly CSV','导入逐时 CSV')+'<input type="file" accept=".csv" id="upload"></label><span role="status" id="filemsg" class="small"></span></div>'+
 '<h3>'+t('Vital signs','生命体征')+'</h3>'+grid('h',[0,1,2,3,4,5,6])+'<details open><summary>'+t('Laboratory results','实验室指标')+'</summary>'+grid('h',labs)+'</details>'+
 '<details><summary>'+t('Repeated measurements within an hour','同一小时内多次测量')+'</summary>'+hint(t('Blank counts default to one for a measured value and zero otherwise. For changes across hours, specify the first reading if the first available hour has multiple readings.','次数留空时，有值按一次、无值按零次。若首个有记录的小时测量多次，且跨小时有记录，请分别补充对应首值。'))+
 '<div class="formgrid">'+firstKeys.map(k=>num('first'+k,t('First ','首次')+names()[dyn.indexOf(k)]+' '+units[dyn.indexOf(k)])).join('')+'</div>'+grid('c',dyn.map((_,i)=>i))+'</details>')+
 '<div class="endtools"><button type="button" id="calculateEnd" class="primary">'+t('Calculate risk','计算风险')+'</button><button type="button" id="clear">'+t('Clear entries','清空指标')+'</button></div></form></div>'+
 '<section class="scorebox"><h2>'+t('Predicted risk','重度 AKI 预测风险')+'</h2>'+
 (local?'<span class="ready" id="readystate"></span>':model)+
 '<div id="outcome" aria-live="polite"></div><div id="scoremsg" class="err" role="alert"></div><button class="primary" type="button" id="calculateSide">'+t('Calculate risk','计算风险')+'</button>'+
 hint(t('LightGBM and decay GRU. Research use only. Enter de-identified values.','LightGBM 与衰减 GRU。仅供科研，请填写去标识化数值。'))+'</section></div>';
};
})();
