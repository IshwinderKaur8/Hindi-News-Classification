/* Dataset-free tests of the public dashboard's aggregate data and calculations.
   Run with Node.js 18+: node --test scripts/test_benchmark_dashboard.cjs */
"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
global.window = {};
require("../docs/site-assets/benchmark-data.js");
const {models,meta} = window.HINDI_BENCHMARK;
const engine = require("../docs/site-assets/benchmark.js");

test("freeze contains exactly 25 unique candidates and 4,982 shared test articles", () => {
  assert.equal(models.length,25);
  assert.equal(new Set(models.map(m=>m.model_id)).size,25);
  assert.ok(models.every(m=>m.test_rows===4982));
  assert.equal(meta.rows.train+meta.rows.val+meta.rows.test,33209);
  assert.equal(Object.values(meta.paired_correctness).reduce((a,b)=>a+b,0),4982);
});

test("group filters, text search, and the no-match state", () => {
  for(const [group,n] of Object.entries({traditional_ml:6,representation:3,optimizer:6,regularization:10}))
    assert.equal(engine.filterModels(models,"",group,"validation_macro_f1","desc").length,n);
  assert.equal(engine.filterModels(models,"linear svm","all","validation_macro_f1","desc")[0].model_id,meta.primary_ml_id);
  assert.equal(engine.filterModels(models,"nonexistent candidate","all","validation_macro_f1","desc").length,0);
});

test("validation ordering and ascending latency ordering", () => {
  const sorted=engine.filterModels(models,"","all","validation_macro_f1","desc");
  assert.equal(sorted[0].model_id,meta.primary_ml_id);
  assert.ok(sorted.every((m,i)=>i===0||m.validation_macro_f1<=sorted[i-1].validation_macro_f1));
  assert.equal(engine.filterModels(models,"","regularization","validation_macro_f1","desc")[0].model_id,meta.primary_dnn_id);
  const speed=engine.filterModels(models,"","all","test_estimated_pipeline_predict_ms_per_article","asc");
  assert.ok(speed.every((m,i)=>i===0||m.test_estimated_pipeline_predict_ms_per_article>=speed[i-1].test_estimated_pipeline_predict_ms_per_article));
  assert.ok(engine.chartScale("test_estimated_pipeline_predict_ms_per_article",models)>=Math.max(...speed.map(m=>m.test_estimated_pipeline_predict_ms_per_article)));
  assert.equal(engine.chartScale("test_macro_f1",models),1);
});

test("primary-pair exact rounding, difference direction, and interval",()=>{
  const a=models.find(m=>m.model_id===meta.primary_ml_id);
  const b=models.find(m=>m.model_id===meta.primary_dnn_id);
  assert.equal(engine.format("test_macro_f1",a.test_macro_f1),"92.53%");
  assert.equal(engine.format("test_macro_f1",b.test_macro_f1),"90.84%");
  assert.equal(engine.delta("test_macro_f1",a.test_macro_f1,b.test_macro_f1),"−1.70 pp");
  assert.equal(engine.delta("test_accuracy",a.test_accuracy,b.test_accuracy),"−1.59 pp");
  const interval=meta.paired_bootstrap.intervals.macro_f1_dnn_minus_ml;
  assert.equal((interval.lower_95*100).toFixed(2),"-2.39");
  assert.equal((interval.upper_95*100).toFixed(2),"-1.00");
  assert.equal(meta.paired_bootstrap.repeats,1000);
});

test("CSV export retains the filtered row count and excludes private fields",()=>{
  const result=engine.csv(models);
  assert.equal(result.split("\r\n").length,26);
  assert.equal(engine.csv(models.slice(0,3)).split("\r\n").length,4);
  assert.ok(!/model_path|pipeline_path|validation_matrix|source_run_signature|\.joblib|\.npz/.test(result));
  for(const m of models)assert.equal(m.test_misclassified,Math.round(m.test_rows*(1-m.test_accuracy)));
});
