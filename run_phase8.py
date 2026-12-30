"""UCS551 Phase 8 — custom tuning and scratch regularization (validation only)."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import platform
import time
from pathlib import Path
from importlib.metadata import version

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from run_phase6 import read_json, digest, verified_artifact, file_manifest, make_plots
from run_phase7 import load_inputs as load_phase7_inputs, save_optimizer_checkpoint, load_optimizer_checkpoint
from src.data_validation import file_hash, write_json
from src.dnn import DenseNeuralNetwork, load_model, save_model
from src.dnn_training import evaluate
from src.optimizer_algorithms import make_optimizer, OPTIMIZER_IDS
from src.regularized_dnn import RegularizedNetwork
from src.tuning_training import train_tuned
from src.tuning_search import (anchor_config, search_plan, combined_candidate, config_key, winner,
                               REGULARIZERS, score_key)

ROOT=Path(__file__).resolve().parent
DEFAULT_REG={"l1":0.,"l2":0.,"dropout":0.,"early_stopping":False,"patience":10,"min_delta":1e-4}


def retry_locked(function, attempts=20, delay=.75):
    """Retry temporary Windows/OS sharing errors without deleting good checkpoints."""
    for i in range(attempts):
        try:return function()
        except PermissionError:
            if i==attempts-1:raise
            print(f"  File temporarily locked; retrying ({i+1}/{attempts-1}) ...",flush=True)
            time.sleep(delay)


def json_save(path,data):
    return retry_locked(lambda:write_json(path,data))


def csv_save(path,df):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    def action():
        df.to_csv(tmp,index=False)
        tmp.replace(path)
    retry_locked(action)


def load_inputs(root):
    inp=load_phase7_inputs(root)
    report_path=root/"dataset/metadata/phase7_summary.json"
    p7=read_json(report_path)
    if (p7["status"]!="READY_FOR_HYPERPARAMETER_TUNING" or p7.get("warnings")
            or p7["phase6_summary_sha256"]!=inp["p6_hash"] or p7["phase6_run_signature"]!=inp["p6"]["run_signature"]
            or p7["input_rows"]!=inp["rows"] or p7["input_sha256"]!=inp["hashes"] or p7["label_order"]!=inp["labels"]
            or p7["representation"]!=inp["selected"]["representation"] or p7["feature_files"]!=inp["files"]
            or p7["feature_artifact_hashes"]!=inp["feature_hashes"]
            or p7["network_config"]!=inp["initial"].config()
            or p7["initial_parameter_sha256"]!=inp["parameter_hash"]):
        raise ValueError("Phase 7 readiness/data/model fingerprint mismatch")
    rows=p7["optimizer_experiments"]
    if len(rows)!=6 or {r["optimizer"] for r in rows}!=set(OPTIMIZER_IDS):
        raise ValueError("All six Phase 7 optimizer results are required")
    if min(rows,key=lambda r:(-r["validation_macro_f1"],r["validation_loss"],r["optimizer"]))!=p7["best_optimizer"]:
        raise ValueError("Inconsistent Phase 7 best optimizer")
    for name in [inp["p6"]["initial_weights"],*inp["files"].values()]:
        verified_artifact(root,p7,name)
    anchor,anchor_row=anchor_config(p7)
    for row in (p7["best_optimizer"],anchor_row):
        path=verified_artifact(root,p7,row["best_weights"])
        model,meta=load_model(path)
        if (model.config()!=inp["initial"].config() or meta["label_order"]!=inp["labels"]
            or meta["representation"]!=p7["representation"] or meta["run_signature"]!=p7["run_signature"]
            or meta["optimizer_config"]["optimizer"]!=row["optimizer"]):
            raise ValueError("Invalid Phase 7 reference checkpoint")
        result=evaluate(model,inp["x"]["val"],inp["y"]["val"],p7["training_config"]["evaluation_batch_size"])[0]
        if abs(result["macro_f1"]-row["validation_macro_f1"])>1e-5:
            raise ValueError("Phase 7 model validation score cannot be reproduced")
    inp.update(p7=p7,p7_hash=file_hash(report_path),anchor=anchor,anchor_row=anchor_row)
    return inp


def network_for(inp,spec,reg):
    cfg=inp["initial"].config()
    cfg.update(layer_sizes=[cfg["layer_sizes"][0],*spec["hidden"],cfg["layer_sizes"][-1]],
               activation_name=spec["activation"],initializer=spec["initializer"])
    model=RegularizedNetwork(**cfg,l1=reg["l1"],l2=reg["l2"],dropout=reg["dropout"],
                             dropout_seed=cfg["seed"]+2)
    initial=inp["initial"]
    if model.layer_sizes==initial.layer_sizes and model.initializer==initial.initializer:
        model.load_state_dict(initial.state_dict())  # exact same arrays even for changed activation
    return model


def parameter_hash(model):
    return digest({k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in model.parameters().items()})


class TrialRunner:
    def __init__(self,root,inp,cfg,signature,fresh):
        self.root=root;self.inp=inp;self.cfg=cfg;self.signature=signature;self.fresh=fresh
        self.models=root/"models/phase8"/signature
        self.metrics=root/"results/metrics/phase8"/signature
        self.plots=root/"results/plots/phase8"/signature
        self.checkpoints=root/"results/metrics/phase8_checkpoints"/signature
        for p in (self.models,self.metrics,self.plots):p.mkdir(parents=True,exist_ok=True)

    def checkpoint(self,trial_id):
        return self.checkpoints/trial_id/"epoch_checkpoint.npz"

    def run(self,trial_id,spec,epochs,regularization=None,from_trial=None):
        reg={**DEFAULT_REG,**(regularization or {})}
        inp=self.inp;root=self.root;cfg=self.cfg
        md=self.metrics/trial_id;mdir=self.models/trial_id
        md.mkdir(parents=True,exist_ok=True);mdir.mkdir(parents=True,exist_ok=True)
        result_path=md/"trial_result.json"
        model=network_for(inp,spec,reg);init_hash=parameter_hash(model)
        base={"trial_id":trial_id,"spec":spec,"regularization":reg,"epoch_budget":epochs,
              "initial_parameter_sha256":init_hash,"parameter_count":model.parameter_count(),
              "selection_metric":"minimum validation loss (early stopping)" if reg["early_stopping"] else "maximum validation Macro F1"}
        if result_path.exists() and not self.fresh:
            cached=read_json(result_path)
            if cached["status"]=="NUMERICAL_FAILURE":
                print(f"{trial_id}: recorded numerical failure; skipping identical retry",flush=True)
                return cached
        cp=self.checkpoint(trial_id)
        if self.fresh:cp.unlink(missing_ok=True)
        resume=load_optimizer_checkpoint(cp,self.signature,trial_id) if cp.exists() else None
        if resume is None and from_trial:
            source=self.checkpoint(from_trial)
            if not source.exists():raise ValueError("Screening checkpoint missing for continuation")
            resume=load_optimizer_checkpoint(source,self.signature,from_trial)
        print(f"\n{trial_id}: {spec['optimizer']} {spec['hidden']} {spec['activation']}/{spec['initializer']} "
              f"lr={spec['learning_rate']} batch={spec['batch_size']} epochs={epochs} reg={reg['l1']},{reg['l2']},{reg['dropout']},early={reg['early_stopping']}",flush=True)
        if resume:print(f"  Resuming after epoch {resume['history'][-1]['epoch']}",flush=True)
        optimizer=make_optimizer(spec["optimizer"],spec["learning_rate"],**spec["hyperparameters"])
        def progress(row):
            # One line every fifth epoch plus start/end, keeping logs readable.
            if row["epoch"]%5==0 or row["epoch"]==epochs:
                print(f"  epoch {row['epoch']:3d} | train loss {row['train_loss']:.5f} | val loss {row['validation_loss']:.5f} | val Macro F1 {row['validation_macro_f1']:.5f}",flush=True)
        x=inp["x"];y=inp["y"]
        try:
            out=train_tuned(model,optimizer,x["train"],y["train"],x["val"],y["val"],epochs=epochs,
                            batch_size=spec["batch_size"],shuffle_seed=cfg["shuffle_seed"],
                            evaluation_batch_size=cfg["evaluation_batch_size"],early_stopping=reg["early_stopping"],
                            patience=reg["patience"],min_delta=reg["min_delta"],resume=resume,progress=progress,
                            checkpoint_callback=lambda s:retry_locked(lambda:save_optimizer_checkpoint(cp,s,self.signature,trial_id)))
        except FloatingPointError as exc:
            completed_epoch=0
            if cp.exists():
                state=load_optimizer_checkpoint(cp,self.signature,trial_id)
                completed_epoch=state["history"][-1]["epoch"]
                csv_save(md/"partial_training_history.csv",pd.DataFrame(state["history"]))
            elif resume is not None:completed_epoch=resume["history"][-1]["epoch"]
            failure={**base,"status":"NUMERICAL_FAILURE","error":str(exc),"epochs_completed":completed_epoch}
            json_save(result_path,failure);print(f"  Numerical failure: {exc}",flush=True)
            return failure
        history=pd.DataFrame(out["history"])
        # If extended budget equals screening budget, persist a copy of the source checkpoint.
        if not cp.exists() and resume is not None:
            retry_locked(lambda:save_optimizer_checkpoint(cp,resume,self.signature,trial_id))
        n=inp["rows"]["train"];last=int(history.epoch.iloc[-1]);updates=math.ceil(n/spec["batch_size"])
        if not np.array_equal(history.parameter_updates,np.arange(last+1)*updates) or (not out["early_stopped"] and last!=epochs):
            raise ValueError("Inconsistent epoch or update budget")
        best_epoch=int(out["best_epoch"]);b=history.iloc[best_epoch];f=history.iloc[-1]
        best_path=mdir/"best_weights.npz";final_path=mdir/"final_weights.npz"
        meta={"label_order":inp["labels"],"representation":inp["selected"]["representation"],"feature_files":inp["files"],
              "run_signature":self.signature,"trial_id":trial_id,"spec":spec,"regularization":reg,
              "initial_parameter_sha256":init_hash,"selection_metric":base["selection_metric"]}
        retry_locked(lambda:save_model(best_path,model,{**meta,"epoch":best_epoch},out["best_state"]))
        retry_locked(lambda:save_model(final_path,model,{**meta,"epoch":last},out["final_state"]))
        best,_=load_model(best_path)
        va=evaluate(best,x["val"],y["val"],cfg["evaluation_batch_size"])[0]
        if abs(va["macro_f1"]-float(b.validation_macro_f1))>1e-5:
            raise ValueError("Saved checkpoint prediction mismatch")
        row={**base,"status":"COMPLETE","epochs_run":last,"best_epoch":best_epoch,"stop_reason":out["stop_reason"],
             "parameter_updates":int(f.parameter_updates),"updates_at_best":int(b.parameter_updates),
             "examples_seen":n*last,"training_update_seconds":float(f.cumulative_update_seconds),
             "training_update_seconds_at_best":float(b.cumulative_update_seconds),
             "monitoring_seconds":float(history.train_evaluation_seconds.sum()+history.validation_evaluation_seconds.sum()),
             **{f"validation_{k}":v for k,v in va.items()},
             "train_loss_at_best":float(b.train_loss),"train_accuracy_at_best":float(b.train_accuracy),
             "train_macro_f1_at_best":float(b.train_macro_f1),"train_penalty_at_best":float(b.train_penalty),
             "macro_f1_gap":float(b.train_macro_f1)-va["macro_f1"],"loss_gap":va["loss"]-float(b.train_loss),
             "final_validation_macro_f1":float(f.validation_macro_f1),"final_validation_loss":float(f.validation_loss),
             "final_train_loss":float(f.train_loss),"final_train_macro_f1":float(f.train_macro_f1),
             "best_weights":best_path.relative_to(root).as_posix(),"final_weights":final_path.relative_to(root).as_posix(),
             "history":(md/"training_history.csv").relative_to(root).as_posix()}
        row["training_plus_monitoring_seconds"]=row["training_update_seconds"]+row["monitoring_seconds"]
        csv_save(md/"training_history.csv",history);json_save(result_path,row)
        return row


def epoch_prefixes(history,budgets):
    rows=[]
    for budget in budgets:
        h=history.loc[history.epoch<=budget]
        if int(h.epoch.iloc[-1])!=budget:raise ValueError("Incomplete epoch trajectory")
        b=h.sort_values(["validation_macro_f1","validation_loss","epoch"],ascending=[False,True,True]).iloc[0]
        f=h.iloc[-1]
        rows.append({"epoch_budget":int(budget),"best_epoch":int(b.epoch),"validation_macro_f1":float(b.validation_macro_f1),
                     "validation_loss":float(b.validation_loss),"final_validation_macro_f1":float(f.validation_macro_f1),
                     "final_validation_loss":float(f.validation_loss),"parameter_updates":int(f.parameter_updates),
                     "training_update_seconds":float(f.cumulative_update_seconds)})
    return rows


def matched_control(runner,tuned,budget):
    """Re-use the exact unregularized trajectory prefix; best weights are identical."""
    h=pd.read_csv(runner.root/tuned["history"]);h=h.loc[h.epoch<=budget].copy()
    f=h.iloc[-1];b=h.sort_values(["validation_macro_f1","validation_loss","epoch"],ascending=[False,True,True]).iloc[0]
    if int(b.epoch)!=tuned["best_epoch"]:raise ValueError("Matched budget does not contain tuned checkpoint")
    md=runner.metrics/"no_regularization";md.mkdir(parents=True,exist_ok=True)
    csv_save(md/"training_history.csv",h)
    row={**tuned,"trial_id":"no_regularization","epoch_budget":int(budget),"epochs_run":int(budget),
         "parameter_updates":int(f.parameter_updates),"examples_seen":runner.inp["rows"]["train"]*int(budget),
         "training_update_seconds":float(f.cumulative_update_seconds),
         "monitoring_seconds":float(h.train_evaluation_seconds.sum()+h.validation_evaluation_seconds.sum()),
         "final_validation_macro_f1":float(f.validation_macro_f1),"final_validation_loss":float(f.validation_loss),
         "final_train_loss":float(f.train_loss),"final_train_macro_f1":float(f.train_macro_f1),
         "final_weights":tuned["final_weights"] if budget==tuned["epochs_run"] else None,
         "history":(md/"training_history.csv").relative_to(runner.root).as_posix(),
         "reused_from_trial":tuned["trial_id"]}
    row["training_plus_monitoring_seconds"]=row["training_update_seconds"]+row["monitoring_seconds"]
    json_save(md/"trial_result.json",row)
    return row


def flattened(rows):
    return pd.DataFrame([{**{k:v for k,v in r.items() if k not in ("spec","regularization")},
                          **{k:(json.dumps(v,sort_keys=True) if isinstance(v,(list,dict)) else v) for k,v in r["spec"].items()},
                          **r["regularization"]} for r in rows])


def create_comparison_plots(runner,factors,epochs_table,regular):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out=runner.plots
    df=pd.DataFrame(factors)
    for factor in ("depth","width","activation","initialization","learning_rate","batch_size","optimizer","momentum"):
        part=df.loc[df.factor==factor]
        fig,ax=plt.subplots(figsize=(8,4))
        vals=part.validation_macro_f1.fillna(0);bars=ax.bar(part.value,vals,color="#2b8cbe")
        for bar,(_,r) in zip(bars,part.iterrows()):
            if r.status!="COMPLETE":ax.text(bar.get_x()+bar.get_width()/2,.02,"Failed",ha="center",rotation=90,fontsize=8)
        ax.set(xlabel=factor.replace("_"," "),ylabel="Validation Macro F1",ylim=(0,1),title=f"{factor.replace('_',' ').title()} comparison")
        ax.tick_params(axis="x",rotation=20);fig.tight_layout();fig.savefig(out/f"{factor}_comparison.png",dpi=140);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4))
    ax.plot(epochs_table.epoch_budget,epochs_table.validation_macro_f1,"o-",label="Best in prefix")
    ax.plot(epochs_table.epoch_budget,epochs_table.final_validation_macro_f1,"s--",label="Final epoch")
    ax.set(xlabel="Epoch budget",ylabel="Validation Macro F1",title="Epoch budget comparison");ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(out/"epoch_budget_comparison.png",dpi=140);plt.close(fig)
    valid=[r for r in regular if r["status"]=="COMPLETE"]
    fig,axes=plt.subplots(1,3,figsize=(15,6))
    names=[r["trial_id"] for r in valid]
    for ax,key,title in [(axes[0],"validation_macro_f1","Validation Macro F1"),
                         (axes[1],"validation_loss","Validation CE loss"),
                         (axes[2],"training_update_seconds","Training update seconds")]:
        ax.barh(names,[r[key] for r in valid],color="#31a354");ax.invert_yaxis();ax.set_title(title)
        if key=="validation_macro_f1":ax.set_xlim(0,1)
    fig.tight_layout();fig.savefig(out/"regularization_comparison.png",dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    for r in valid:
        h=pd.read_csv(runner.root/r["history"])
        for ax,k in zip(axes,("validation_loss","validation_macro_f1")):
            ax.plot(h.epoch,h[k],label=r["trial_id"],lw=1)
    axes[0].set(xlabel="Epoch",ylabel="Validation CE loss",title="Regularization learning curves")
    axes[1].set(xlabel="Epoch",ylabel="Validation Macro F1",title="Generalization by epoch")
    axes[1].legend(fontsize=7);fig.tight_layout();fig.savefig(out/"regularization_learning_curves.png",dpi=140);plt.close(fig)
    fig,axes=plt.subplots(math.ceil(len(valid)/2),2,figsize=(11,3*math.ceil(len(valid)/2)),squeeze=False)
    for ax,r in zip(axes.flat,valid):
        h=pd.read_csv(runner.root/r["history"])
        ax.plot(h.epoch,h.train_loss,label="Training CE")
        ax.plot(h.epoch,h.validation_loss,label="Validation CE")
        ax.axvline(r["best_epoch"],color="gray",ls="--",lw=1,label="Selected epoch")
        ax.set(title=r["trial_id"],xlabel="Epoch",ylabel="Cross-entropy")
        ax.grid(alpha=.2)
    axes.flat[0].legend(fontsize=8)
    for ax in list(axes.flat)[len(valid):]:ax.set_visible(False)
    fig.tight_layout();fig.savefig(out/"overfitting_analysis.png",dpi=140);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,5))
    ax.barh(names,[r["macro_f1_gap"] for r in valid],color="#756bb1");ax.invert_yaxis()
    ax.set(xlabel="Training Macro F1 − validation Macro F1",title="Generalization gap at selected epoch")
    fig.tight_layout();fig.savefig(out/"generalization_gap.png",dpi=140);plt.close(fig)


def selected_outputs(runner,row):
    root=runner.root;inp=runner.inp;cfg=runner.cfg
    model,_=load_model(root/row["best_weights"])
    va,cm,per_class,pred,prob=evaluate(model,inp["x"]["val"],inp["y"]["val"],cfg["evaluation_batch_size"],True)
    va["roc_auc_ovr_macro"]=float(roc_auc_score(inp["y"]["val"],prob,multi_class="ovr",average="macro",labels=np.arange(len(inp["labels"]))))
    tr=evaluate(model,inp["x"]["train"],inp["y"]["train"],cfg["evaluation_batch_size"])[0]
    labels=np.array(inp["labels"]);md=runner.metrics/"selected";md.mkdir(parents=True,exist_ok=True)
    matrix=pd.DataFrame(cm,columns=labels);matrix.insert(0,"actual",labels)
    csv_save(md/"confusion_matrix.csv",matrix)
    csv_save(md/"per_class_metrics.csv",pd.DataFrame({"label":labels,**per_class}))
    preds=pd.DataFrame({"article_id":inp["ids"]["val"],"true_label":labels[inp["y"]["val"]],
                        "predicted_label":labels[pred],"confidence":prob.max(1)})
    for i,label in enumerate(labels):preds[f"prob_{label}"]=prob[:,i]
    csv_save(md/"validation_predictions.csv",preds)
    json_save(md/"validation_report.json",{"train":tr,"validation":va,"selected":row})
    h=pd.read_csv(root/row["history"])
    make_plots(h,cm,prob,inp["y"]["val"],list(labels),runner.plots/"selected")
    return va


def run_phase8(root=ROOT,screen_epochs=50,epoch_budgets=(50,100,200),threads=None,fresh=False):
    root=Path(root).resolve();started=time.perf_counter()
    budgets=sorted(set(int(e) for e in epoch_budgets))
    if screen_epochs<1 or not budgets or budgets[0]!=screen_epochs or (threads is not None and threads<1):
        raise ValueError("First epoch budget must equal positive screening epochs")
    with threadpool_limits(limits=threads or 4):inp=load_inputs(root)
    cfg={"screen_epochs":int(screen_epochs),"epoch_budgets":budgets,"threads":threads or inp["p7"]["training_config"]["threads"],
         "shuffle_seed":inp["p7"]["training_config"]["shuffle_seed"],
         "evaluation_batch_size":inp["p7"]["training_config"]["evaluation_batch_size"],
         "dropout_seed":inp["initial"].seed+2}
    plan,groups=search_plan(inp["anchor"],inp["p7"])
    code_root=Path(__file__).parent
    signature=digest({"phase7_summary_sha256":inp["p7_hash"],"feature_hashes":inp["feature_hashes"],
                     "initial_parameter_sha256":inp["parameter_hash"],"config":cfg,"plan":plan,"groups":groups,
                     "regularizers":REGULARIZERS,
                     "versions":{k:version(k) for k in ["numpy","scikit-learn","scipy","threadpoolctl"]},
                     "code":{p.name:file_hash(p) for p in [Path(__file__),code_root/"run_phase7.py",
                             *[code_root/"src"/(n+".py") for n in ("dnn","dnn_training","optimizers","optimizer_algorithms",
                               "regularized_dnn","tuning_training","tuning_search")]]}})
    runner=TrialRunner(root,inp,cfg,signature,fresh)
    base={"run_signature":signature,"phase7_run_signature":inp["p7"]["run_signature"],"phase7_summary_sha256":inp["p7_hash"],
          "input_rows":inp["rows"],"input_sha256":inp["hashes"],"label_order":inp["labels"],
          "representation":inp["selected"]["representation"],"feature_files":inp["files"],"feature_artifact_hashes":inp["feature_hashes"],
          "phase6_initial_weights":inp["p6"]["initial_weights"],"phase6_initial_parameter_sha256":inp["parameter_hash"],
          "training_config":cfg,"anchor_config":inp["anchor"],"anchor_phase7_result":inp["anchor_row"],
          "phase5_reference_validation_macro_f1":inp["p7"].get("phase5_reference_validation_macro_f1"),
          "phase6_reference_validation_macro_f1":inp["selected"]["validation_macro_f1"],
          "phase7_reference_validation_macro_f1":inp["p7"]["best_optimizer"]["validation_macro_f1"],
          "test_policy":"Test file byte fingerprint only; no test rows parsed, transformed, predicted or scored."}
    summary=root/"dataset/metadata/phase8_summary.json"
    json_save(summary,{"status":"RUNNING",**base,"screening_trials_planned":len(plan)})
    json_save(runner.models/"config.json",base)
    json_save(runner.models/"label_mapping.json",{str(i):label for i,label in enumerate(inp["labels"])})
    json_save(runner.metrics/"search_plan.json",{"planned_trials":plan,"factor_groups":groups})
    with threadpool_limits(limits=cfg["threads"]):
        completed={}
        for i,(key,spec) in enumerate(plan.items(),1):
            print(f"Screening trial {i}/{len(plan)}",flush=True)
            completed[key]=runner.run("screen_"+key,spec,screen_epochs)
            csv_save(runner.metrics/"screening_trials.csv",flattened(list(completed.values())))
        anchor_row=completed[config_key(inp["anchor"])]
        if anchor_row["status"]!="COMPLETE":raise RuntimeError("Phase 7 anchor could not be reproduced")
        parity={"comparable":screen_epochs==inp["anchor_row"]["epochs"],"phase7_macro_f1":inp["anchor_row"]["validation_macro_f1"],
                "phase8_anchor_macro_f1":anchor_row["validation_macro_f1"],
                "difference":anchor_row["validation_macro_f1"]-inp["anchor_row"]["validation_macro_f1"]}
        joint=combined_candidate(inp["anchor"],groups,completed)
        joint_key=config_key(joint)
        if joint_key not in completed:completed[joint_key]=runner.run("screen_"+joint_key,joint,screen_epochs)
        joint_result=completed[joint_key]
        screen_best=winner(list(completed.values()))
        csv_save(runner.metrics/"screening_trials.csv",flattened(list(completed.values())))
        factors=[]
        for factor,values in groups.items():
            for entry in values:
                r=completed[entry["trial_id"]]
                factors.append({"factor":factor,"value":entry["value"],"trial_id":r["trial_id"],"status":r["status"],
                                "validation_macro_f1":r.get("validation_macro_f1"),"validation_loss":r.get("validation_loss"),
                                "training_update_seconds":r.get("training_update_seconds"),"best_epoch":r.get("best_epoch")})
        csv_save(runner.metrics/"factor_comparison.csv",pd.DataFrame(factors))
        tuned=runner.run("epoch_extension",screen_best["spec"],max(budgets),from_trial=screen_best["trial_id"])
        if tuned["status"]!="COMPLETE":
            json_save(summary,{"status":"REVIEW_REQUIRED",**base,"screening_trials":list(completed.values()),
                               "epoch_extension_failure":tuned})
            return read_json(summary)
        h=pd.read_csv(root/tuned["history"])
        prefix=epoch_prefixes(h,budgets)
        selected_budget=min(prefix,key=lambda r:(-r["validation_macro_f1"],r["validation_loss"],r["epoch_budget"]))["epoch_budget"]
        csv_save(runner.metrics/"epoch_budget_comparison.csv",pd.DataFrame(prefix))
        control=matched_control(runner,tuned,selected_budget)
        regular=[control]
        for reg_id,params in REGULARIZERS:
            regular.append(runner.run(reg_id,tuned["spec"],selected_budget,params))
            csv_save(runner.metrics/"regularization_comparison.csv",flattened(regular))
            json_save(summary,{"status":"RUNNING",**base,"screening_trials_completed":len(completed),
                               "best_tuned":tuned,"regularization_trials_completed":len(regular)})
        best_regularized=winner(regular[1:]) if any(r["status"]=="COMPLETE" for r in regular[1:]) else None
        selected=winner(regular)
        csv_save(runner.metrics/"regularization_comparison.csv",flattened(regular))
        csv_save(runner.metrics/"all_trials.csv",flattened([*completed.values(),tuned,*regular]))
        va=selected_outputs(runner,selected)
        create_comparison_plots(runner,factors,pd.DataFrame(prefix),regular)
    # Selected checkpoint metadata refers to training-only regularizers; inference uses unchanged DenseNeuralNetwork.
    json_save(runner.models/"best_dnn.json",selected)
    warnings=[]
    if parity["comparable"] and abs(parity["difference"])>.005:warnings.append("Anchor differs from Phase 7 by more than .005 Macro F1.")
    if any(r["status"]!="COMPLETE" for r in regular):warnings.append("At least one regularization comparison failed numerically; review required.")
    failed=[r for r in completed.values() if r["status"]!="COMPLETE"]
    artifacts=file_manifest(root,list(dict.fromkeys([*[root/p for p in inp["files"].values()],inp["initial_path"],
                        *[p for folder in (runner.models,runner.metrics,runner.plots) for p in folder.rglob("*") if p.is_file() and not p.name.endswith(".tmp")]])))
    report={"status":"REVIEW_REQUIRED" if warnings else "READY_FOR_FINAL_EVALUATION",**base,
            "anchor_reproduction":parity,"screening_trials":list(completed.values()),"screening_trials_planned":len(plan),
            "screening_numerical_failures":failed,"factor_groups":groups,"combined_candidate":joint_result,
            "best_screened":screen_best,"epoch_budget_comparison":prefix,"selected_epoch_budget":selected_budget,
            "best_tuned":tuned,"regularization_experiments":regular,"best_regularized":best_regularized,
            "best_dnn":selected,"selected_validation_metrics":va,"artifact_hashes":artifacts,"warnings":warnings,
            "selection_metric":"Validation Macro F1, then lower validation categorical CE, then fewer parameters, then stable trial ID. Early stopping restores min validation CE (ties higher F1).",
            "elapsed_seconds_this_run":time.perf_counter()-started,
            "runtime":{"python":platform.python_version(),"packages":{k:version(k) for k in ["numpy","pandas","scikit-learn","threadpoolctl","matplotlib"]}},
            "limitations":["Bounded one-factor search plus one combined candidate, not exhaustive; interaction effects may be missed.",
                           "Single seed; all selection uses repeatedly reused validation data, so estimates are optimistic relative to held-out test.",
                           "Epoch budgets are prefixes of one continued trajectory; no separate training is required for earlier budgets.",
                           "Regularization comparisons share the chosen architecture, optimizer and initial weights and maximum epoch budget; early stopping may use fewer updates.",
                           "Failed numerical screening trials are explicitly reported and excluded from ranking.",
                           "No test evaluation. Manual annotation and source/license review remain separate."]}
    json_save(summary,report)
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screen-epochs",type=int,default=50)
    parser.add_argument("--epoch-budgets",type=int,nargs="+",default=[50,100,200])
    parser.add_argument("--threads",type=int)
    parser.add_argument("--fresh",action="store_true")
    a=parser.parse_args()
    result=run_phase8(screen_epochs=a.screen_epochs,epoch_budgets=a.epoch_budgets,threads=a.threads,fresh=a.fresh)
    out={"status":result["status"]}
    if "best_dnn" in result:
        out.update(best_screened=result["best_screened"]["spec"],selected_epoch_budget=result["selected_epoch_budget"],
                   best_dnn={k:result["best_dnn"][k] for k in ("trial_id","spec","regularization","best_epoch","validation_macro_f1","validation_accuracy","validation_loss")},
                   anchor_reproduction=result["anchor_reproduction"])
    print(json.dumps(out,indent=2))
    print("Full report: dataset/metadata/phase8_summary.json")
