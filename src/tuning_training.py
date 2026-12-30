"""Resumable epoch training with explicit early stopping and clean metrics."""
from __future__ import annotations
import time
import numpy as np
from src.dnn_training import evaluate, minibatches, make_history_row


def train_tuned(model,optimizer,x_train,y_train,x_val,y_val,epochs,batch_size,
                shuffle_seed=43,evaluation_batch_size=1024,early_stopping=False,
                patience=10,min_delta=1e-4,resume=None,checkpoint_callback=None,progress=None):
    if epochs<1 or batch_size<1 or patience<1 or min_delta<0 or not np.isfinite(min_delta):
        raise ValueError("Invalid training budget or stopping parameters")
    rng=np.random.default_rng(shuffle_seed)
    def key(row):
        return ((-row["validation_loss"],row["validation_macro_f1"]) if early_stopping
                else (row["validation_macro_f1"],-row["validation_loss"]))
    def row_at(epoch,batch_objective,update_seconds,elapsed):
        t=evaluate(model,x_train,y_train,evaluation_batch_size)[0]
        v=evaluate(model,x_val,y_val,evaluation_batch_size)[0]
        row=make_history_row(epoch,optimizer.updates,t,v,batch_objective,update_seconds,elapsed,optimizer.learning_rate)
        row["mean_pre_update_batch_objective"]=batch_objective
        # Phase 6 row key is valid only when objective is pure CE.
        if model.l1 or model.l2:row["mean_pre_update_batch_loss"]=None
        row["train_penalty"]=model.penalty()
        row["train_objective_without_dropout"]=t["loss"]+row["train_penalty"]
        if not all(np.isfinite(v) for v in (row["train_penalty"],row["train_objective_without_dropout"])):
            raise FloatingPointError("Nonfinite regularized objective")
        return row
    if resume is None:
        history=[row_at(0,None,0.,0.)];best=model.state_dict();best_epoch=0
        monitor=history[0]["validation_loss"];stale=0;stopped=False
        if progress:progress(history[-1])
    else:
        model.load_state_dict(resume["current_state"]);optimizer.load_state_dict(resume["optimizer_state"])
        rng.bit_generator.state=resume["rng_state"]
        model.dropout_rng.bit_generator.state=resume["dropout_rng_state"]
        history=list(resume["history"]);best=resume["best_state"];best_epoch=int(resume["best_epoch"])
        monitor=float(resume["monitor_reference"]);stale=int(resume["stale_epochs"]);stopped=bool(resume["early_stopped"])
        if (not history or history[-1]["epoch"]>epochs or history[-1]["parameter_updates"]!=optimizer.updates
                or not 0<=best_epoch<len(history) or (stopped and not early_stopping)):
            raise ValueError("Invalid resume state")
    best_key=key(history[best_epoch])
    elapsed=float(history[-1]["cumulative_update_seconds"])
    if not stopped:
        for epoch in range(history[-1]["epoch"]+1,epochs+1):
            start=time.perf_counter();total=0.
            with np.errstate(over="raise",invalid="raise",divide="raise",under="ignore"):
                for idx in minibatches(len(x_train),batch_size,rng):
                    obj,grads=model.loss_and_gradients(x_train[idx],y_train[idx])
                    if not np.isfinite(obj):raise FloatingPointError("Nonfinite batch objective")
                    optimizer.step(model.parameters(),grads);total+=obj*len(idx)
                update_seconds=time.perf_counter()-start;elapsed+=update_seconds
                row=row_at(epoch,total/len(x_train),update_seconds,elapsed)
            history.append(row)
            if key(row)>best_key:
                best_key=key(row);best_epoch=epoch;best=model.state_dict()
            if early_stopping:
                if row["validation_loss"]<monitor-min_delta:
                    monitor=row["validation_loss"];stale=0
                else:stale+=1
                stopped=stale>=patience
            state={"current_state":model.state_dict(),"best_state":best,"best_epoch":best_epoch,
                   "optimizer_state":optimizer.state_dict(),"rng_state":rng.bit_generator.state,
                   "dropout_rng_state":model.dropout_rng.bit_generator.state,"history":history,
                   "monitor_reference":monitor,"stale_epochs":stale,"early_stopped":stopped}
            if checkpoint_callback:checkpoint_callback(state)
            if progress:progress(row)
            if stopped:break
    return {"history":history,"best_state":best,"best_epoch":best_epoch,"final_state":model.state_dict(),
            "optimizer_state":optimizer.state_dict(),"early_stopped":stopped,
            "stop_reason":"patience_exhausted" if stopped else "epoch_budget"}
