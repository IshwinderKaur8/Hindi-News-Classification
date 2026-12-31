(() => {
  "use strict";
  const GROUPS = Object.freeze({
    traditional_ml: {label:"Traditional ML", className:"ml"},
    representation: {label:"Representation", className:"repr"},
    optimizer: {label:"Optimizer", className:"optim"},
    regularization: {label:"Regularization", className:"reg"}
  });
  const METRICS = Object.freeze({
    validation_macro_f1:{label:"Validation Macro-F1",type:"percent",direction:"desc",context:"Validation Macro-F1 was the original selection criterion."},
    validation_accuracy:{label:"Validation accuracy",type:"percent",direction:"desc",context:"Validation accuracy is the fraction of correctly classified validation articles."},
    test_macro_f1:{label:"Test Macro-F1",type:"percent",direction:"desc",context:"Frozen test Macro-F1 weights each category equally. Test rankings are descriptive."},
    test_accuracy:{label:"Test accuracy",type:"percent",direction:"desc",context:"Fraction of correctly classified held-out articles."},
    test_macro_precision:{label:"Test macro precision",type:"percent",direction:"desc",context:"Unweighted mean of per-class precision on the frozen test set."},
    test_macro_recall:{label:"Test macro recall",type:"percent",direction:"desc",context:"Unweighted mean of per-class recall on the frozen test set."},
    test_weighted_f1:{label:"Test weighted F1",type:"percent",direction:"desc",context:"F1 averaged by true-class support on the frozen test set."},
    test_roc_auc_ovr_macro:{label:"Test macro ROC-AUC",type:"auc",direction:"desc",context:"Macro one-vs-rest AUC from class scores; SVM margins are not probabilities."},
    test_estimated_pipeline_predict_ms_per_article:{label:"Estimated prediction time",type:"ms",direction:"asc",context:"Recorded per-article pipeline estimate in milliseconds; smaller is faster in this environment."},
    test_misclassified:{label:"Test errors",type:"integer",direction:"asc",context:"Number of incorrect predictions among 4,982 held-out articles."}
  });
  const TABLE_METRICS = ["validation_macro_f1","test_macro_f1","test_accuracy","test_roc_auc_ovr_macro","test_estimated_pipeline_predict_ms_per_article","test_misclassified"];
  const PAIR_METRICS = ["validation_macro_f1","validation_accuracy","test_macro_f1","test_accuracy","test_macro_precision","test_macro_recall","test_weighted_f1","test_roc_auc_ovr_macro","test_estimated_pipeline_predict_ms_per_article","test_misclassified"];
  const EXPORT_FIELDS = ["model_id","name","family","group","feature_representation","feature_dimensions","validation_macro_f1","validation_accuracy","test_macro_f1","test_accuracy","test_macro_precision","test_macro_recall","test_weighted_f1","test_roc_auc_ovr_macro","test_estimated_pipeline_predict_ms_per_article","test_misclassified","test_rows","parameter_count","best_epoch","training_model_seconds","training_seconds_basis","score_kind"];
  const nf = new Intl.NumberFormat("en-US");
  const valid = n => typeof n === "number" && Number.isFinite(n);
  function format(metric,value) {
    if (!valid(value)) return "—";
    const t = METRICS[metric].type;
    if (t === "percent") return (value*100).toFixed(2)+"%";
    if (t === "auc") return value.toFixed(4);
    if (t === "ms") return value.toFixed(3);
    return nf.format(value);
  }
  function delta(metric,a,b) {
    if (!valid(a) || !valid(b)) return "—";
    const t = METRICS[metric].type, x=b-a, sign=x<0?"−":x>0?"+":"";
    const amount=Math.abs(x);
    if (t==="percent") return sign+(amount*100).toFixed(2)+" pp";
    if (t==="auc") return sign+amount.toFixed(4);
    if (t==="ms") return sign+amount.toFixed(3)+" ms";
    return sign+nf.format(amount);
  }
  function filterModels(models,query,group,metric,direction) {
    const q=query.trim().toLocaleLowerCase();
    return models.filter(m => (group==="all"||m.group===group) && (!q||
      [m.name,m.model_id,m.feature_representation,GROUPS[m.group]?.label,m.family].join(" ").toLocaleLowerCase().includes(q)))
      .sort((a,b) => {
        const x=a[metric],y=b[metric];
        if(!valid(x))return valid(y)?1:a.name.localeCompare(b.name);
        if(!valid(y))return -1;
        return ((direction==="asc"?1:-1)*(x-y))||a.name.localeCompare(b.name)||a.model_id.localeCompare(b.model_id);
      });
  }
  function chartScale(metric,models) {
    const t=METRICS[metric].type;
    if(t==="percent"||t==="auc")return 1;
    const max=Math.max(0,...models.map(m=>valid(m[metric])?m[metric]:0));
    if(t==="ms")return Math.max(.5,Math.ceil(max*2)/2);
    return Math.max(100,Math.ceil(max/100)*100);
  }
  function csv(models) {
    const quote=v=>v===null||v===undefined?"":'"'+String(v).replaceAll('"','""')+'"';
    return "\uFEFF"+[EXPORT_FIELDS.join(","),...models.map(m=>EXPORT_FIELDS.map(k=>quote(m[k])).join(","))].join("\r\n");
  }
  if (typeof module==="object" && module.exports) module.exports={GROUPS,METRICS,format,delta,filterModels,chartScale,csv};
  if (typeof document==="undefined")return;
  const $=s=>document.querySelector(s), $$=s=>[...document.querySelectorAll(s)];
  const data=window.HINDI_BENCHMARK;
  if (!data || !Array.isArray(data.models) || data.models.length!==25) {
    $("#dashboard-error").hidden=false;
    $$("#main button,#main select,#main input").forEach(x=>x.disabled=true);
    return;
  }
  const {models,meta}=data;
  const byId=new Map(models.map(m=>[m.model_id,m]));
  const state={query:"",group:"all",metric:"validation_macro_f1",direction:"desc",limit:10};
  let matching=[], inspected=null, opener=null, afterClose=null, toastTimeout;
  const make=(tag,text,className)=>{
    const el=document.createElement(tag);
    if(text!==undefined&&text!==null)el.textContent=String(text);
    if(className)el.className=className;
    return el;
  };
  function toast(message){
    const el=$("#benchmark-toast");el.textContent=message;el.hidden=false;
    clearTimeout(toastTimeout);toastTimeout=setTimeout(()=>el.hidden=true,2400);
  }
  function selectionLabel(model) {
    if(model.model_id===meta.selected_id)return "Selected deployment";
    if(model.model_id===meta.primary_dnn_id)return "Selected scratch DNN";
    return "";
  }
  function groupBadge(model){
    const group=GROUPS[model.group], el=make("span",null,"group-text");
    const dot=make("i",null,"group-dot "+group.className);dot.setAttribute("aria-hidden","true");
    el.append(dot,document.createTextNode(group.label));return el;
  }
  function modelButton(model,className) {
    const button=make("button",model.name,className);
    button.type="button";
    button.setAttribute("aria-label","Inspect "+model.name);
    button.addEventListener("click",()=>openCandidate(model,button));
    return button;
  }
  function updateChart(){
    const key=state.metric, def=METRICS[key], scale=chartScale(key,models);
    $("#ranking-title").textContent=def.label;
    $("#ranking-context").textContent=def.context;
    const chart=$("#rank-chart"),axis=$("#rank-axis");
    chart.replaceChildren();axis.replaceChildren();
    const shown=matching.slice(0,state.limit);
    if(!shown.length){
      chart.append(make("p","No candidates match the current filters.","empty-state"));
      $("#chart-footnote").textContent="Change your search or reset filters to explore the benchmark.";
      return;
    }
    for(const model of shown){
      const row=make("div",null,"rank-row");
      row.setAttribute("role","listitem");
      const label=make("div",null,"rank-name");
      const dot=make("i",null,"group-dot "+GROUPS[model.group].className);
      dot.setAttribute("aria-hidden","true");
      label.append(dot,modelButton(model,"rank-model"));
      const track=make("div",null,"rank-track");
      track.setAttribute("aria-hidden","true");
      const v=model[key],bar=make("div",null,"candidate-bar "+GROUPS[model.group].className);
      bar.style.width=(valid(v)?Math.max(0,Math.min(100,100*v/scale)):0)+"%";
      track.append(bar); row.append(label,track,make("strong",format(key,v),"rank-value"));chart.append(row);
    }
    for(let i=0;i<=4;i++){
      const v=scale*i/4;
      const s=def.type==="percent"?Math.round(v*100)+"%":def.type==="auc"?v.toFixed(2):def.type==="ms"?v.toFixed(2):nf.format(Math.round(v));
      axis.append(make("span",s));
    }
    $("#chart-footnote").textContent="Chart shows "+shown.length+" of "+matching.length+" matching candidates; the table includes all matches."+(def.type==="ms"?" Axis in recorded milliseconds.":def.type==="integer"?" Axis in incorrect article counts.":" Axis starts at zero.");
  }
  function updateTable(){
    const body=$("#candidate-rows");body.replaceChildren();
    if(!matching.length){
      const row=make("tr"),cell=make("td","No matching candidates.","empty-state");
      cell.colSpan=8;row.append(cell);body.append(row);
    }
    for(const model of matching){
      const row=make("tr"),name=make("th");name.scope="row";
      const nameButton=modelButton(model,"candidate-name"),selection=selectionLabel(model);
      if(selection)nameButton.append(make("span",selection,"selected-label"));
      name.append(nameButton);const group=make("td");group.append(groupBadge(model));row.append(name,group);
      for(const key of TABLE_METRICS){
        const cell=make("td",format(key,model[key]),key===state.metric?"active-metric":undefined);
        row.append(cell);
      }
      body.append(row);
    }
    $$("#candidate-table [data-sort]").forEach(button=>{
      const sorted=button.dataset.sort===state.metric, th=button.parentElement;
      th.removeAttribute("aria-sort");
      if(sorted)th.setAttribute("aria-sort",state.direction==="asc"?"ascending":"descending");
      button.querySelector(".sort-arrow").textContent=sorted?(state.direction==="asc"?"↑":"↓"):"";
    });
  }
  function update(){
    matching=filterModels(models,state.query,state.group,state.metric,state.direction);
    $("#filter-status").textContent="Showing "+matching.length+" of "+models.length+" candidates";
    $("#download-filtered").disabled=matching.length===0;
    updateChart();updateTable();
  }
  function changeMetric(key,toggle){
    if(!METRICS[key])return;
    const same=state.metric===key;
    state.direction=same&&toggle?(state.direction==="desc"?"asc":"desc"):METRICS[key].direction;
    state.metric=key;
    $("#metric-filter").value=key;$("#sort-direction").value=state.direction;update();
  }
  $("#model-search").addEventListener("input",e=>{state.query=e.target.value;update()});
  $("#group-filter").addEventListener("change",e=>{state.group=e.target.value;update()});
  $("#metric-filter").addEventListener("change",e=>changeMetric(e.target.value,false));
  $("#sort-direction").addEventListener("change",e=>{state.direction=e.target.value;update()});
  $("#chart-limit").addEventListener("change",e=>{state.limit=Number(e.target.value);updateChart()});
  $$("[data-sort]").forEach(btn=>btn.addEventListener("click",()=>changeMetric(btn.dataset.sort,true)));
  $("#reset-filters").addEventListener("click",()=>{
    Object.assign(state,{query:"",group:"all",metric:"validation_macro_f1",direction:"desc",limit:10});
    for(const [id,value] of [["#model-search",""],["#group-filter","all"],["#metric-filter",state.metric],["#sort-direction",state.direction],["#chart-limit","10"]])$(id).value=value;
    update();
  });
  function download(rows,filename){
    if(!rows.length)return;
    const blob=new Blob([csv(rows)],{type:"text/csv;charset=utf-8;"});
    const url=URL.createObjectURL(blob),link=make("a");
    link.href=url;link.download=filename;document.body.append(link);link.click();link.remove();
    setTimeout(()=>URL.revokeObjectURL(url),1200);
    toast("Prepared "+rows.length+" recorded candidates for download.");
  }
  $("#download-top").addEventListener("click",()=>download(filterModels(models,"","all","validation_macro_f1","desc"),"hindi_news_frozen_benchmark.csv"));
  $("#download-filtered").addEventListener("click",()=>download(matching,"hindi_news_filtered_benchmark.csv"));
  // The comparison selectors remain independent from the explorer filters.
  for(const select of [$("#model-a"),$("#model-b")]){
    for(const [key,group] of Object.entries(GROUPS)){
      const optgroup=make("optgroup");optgroup.label=group.label;
      for(const model of models.filter(m=>m.group===key)){
        const option=make("option",model.name);option.value=model.model_id;optgroup.append(option);
      }
      select.append(optgroup);
    }
    select.addEventListener("change",updatePair);
  }
  function updatePair(){
    const a=byId.get($("#model-a").value),b=byId.get($("#model-b").value);
    if(!a||!b)return;
    const desc=m=>GROUPS[m.group].label+" · "+nf.format(m.feature_dimensions)+" features"+(selectionLabel(m)?" · "+selectionLabel(m):"");
    $("#label-a").textContent=desc(a);$("#label-b").textContent=desc(b);
    $("#same-model").hidden=a.model_id!==b.model_id;
    const body=$("#pair-rows");body.replaceChildren();
    for(const key of PAIR_METRICS){
      const row=make("tr"),label=make("th",METRICS[key].label);label.scope="row";
      const vA=a[key],vB=b[key];
      const cls=valid(vA)&&valid(vB)&&vA!==vB?((METRICS[key].direction==="desc"?vB>vA:vB<vA)?"delta-positive":"delta-negative"):"";
      const suffix=METRICS[key].type==="ms"?" ms":"";
      row.append(label,make("td",format(key,vA)+suffix,"a-value"),make("td",format(key,vB)+suffix,"b-value"),make("td",delta(key,vA,vB),cls));body.append(row);
    }
  }
  function resetPair(){
    $("#model-a").value=meta.primary_ml_id;$("#model-b").value=meta.primary_dnn_id;updatePair();
  }
  $("#reset-comparison").addEventListener("click",resetPair);
  // Inspect a single candidate without revealing article-level predictions or model weights.
  const dialog=$("#candidate-dialog");
  function openCandidate(model,button){
    inspected=model;opener=button;afterClose=null;
    $("#candidate-title").textContent=model.name;
    $("#candidate-group").textContent=GROUPS[model.group].label+(selectionLabel(model)?" · "+selectionLabel(model):"");
    const metrics=$("#detail-metrics");metrics.replaceChildren();
    for(const key of ["validation_macro_f1","test_macro_f1","test_accuracy","test_macro_precision","test_macro_recall","test_roc_auc_ovr_macro"]){
      const item=make("div");item.append(make("span",METRICS[key].label),make("strong",format(key,model[key])));metrics.append(item);
    }
    const detail=$("#detail-metadata");detail.replaceChildren();
    const pairs=[
      ["Representation",model.feature_representation.replaceAll("_"," ")],
      ["Feature dimensions",nf.format(model.feature_dimensions)],
      ["Trainable parameters",valid(model.parameter_count)?nf.format(model.parameter_count):"Not recorded / not applicable"],
      ["Best epoch",valid(model.best_epoch)?nf.format(model.best_epoch):"Not applicable"],
      ["Score type",model.score_kind==="decision_function"?"Decision margin (not probability)":"Class probabilities"],
      ["Test errors",nf.format(model.test_misclassified)+" / "+nf.format(model.test_rows)],
      ["Estimated latency",format("test_estimated_pipeline_predict_ms_per_article",model.test_estimated_pipeline_predict_ms_per_article)+" ms/article"],
      ["Recorded training time",valid(model.training_model_seconds)?model.training_model_seconds.toFixed(2)+" s":"Not recorded"],
      ["Training-time basis",model.training_seconds_basis]
    ];
    for(const [key,value] of pairs){
      const item=make("div");item.append(make("dt",key),make("dd",value));detail.append(item);
    }
    $("#detail-config").textContent=JSON.stringify(model.parameters,null,2);
    if(typeof dialog.showModal==="function")dialog.showModal();else dialog.setAttribute("open","");
    dialog.querySelector(".dialog-close").focus();
  }
  dialog.querySelector(".dialog-close").addEventListener("click",()=>dialog.close());
  dialog.addEventListener("click",e=>{
    if(e.target===dialog){const r=dialog.getBoundingClientRect();if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)dialog.close();}
  });
  dialog.addEventListener("close",()=>{
    if(afterClose){$("#compare").scrollIntoView({block:"start"});afterClose.focus();afterClose=null;}
    else if(opener&&opener.isConnected)opener.focus();
  });
  for(const [id,select] of [["#use-model-a","#model-a"],["#use-model-b","#model-b"]]){
    $(id).addEventListener("click",()=>{
      if(!inspected)return;const target=$(select);target.value=inspected.model_id;updatePair();afterClose=target;dialog.close();
    });
  }
  // Primary-pair aggregates from Phase 9, independent of user-selected comparison.
  const counts=meta.paired_correctness,total=meta.rows.test;
  const pairs=[["Both correct",counts.both_correct],["SVM only correct",counts.ml_only_correct],["DNN only correct",counts.dnn_only_correct],["Both incorrect",counts.both_wrong]];
  const band=$("#correctness-band"),legend=$("#correctness-legend");
  for(const [i,[name,count]] of pairs.entries()){
    const seg=make("span",null,"correct-"+i);seg.style.width=(count/total*100)+"%";seg.title=name+": "+nf.format(count);band.append(seg);
    const row=make("div"),dt=make("dt"),dot=make("i",null,"group-dot correct-"+i);
    dot.setAttribute("aria-hidden","true");dt.append(dot,document.createTextNode(name));row.append(dt,make("dd",nf.format(count)));legend.append(row);
  }
  band.setAttribute("aria-label",pairs.map(([label,count])=>label+" "+nf.format(count)).join(", "));
  update();resetPair();
})();
