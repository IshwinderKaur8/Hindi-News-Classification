"""Scratch mini-batch training, evaluation, and resumable epoch state."""
from __future__ import annotations
import time
import numpy as np
from src.dnn import class_indices, log_softmax


def minibatches(n,batch_size,rng,shuffle=True):
    if n<1 or batch_size<1:raise ValueError("Positive sample and batch size required")
    order=rng.permutation(n) if shuffle else np.arange(n)
    for start in range(0,n,batch_size):yield order[start:start+batch_size]


def metrics_from_confusion(matrix):
    matrix=np.asarray(matrix)
    tp=np.diag(matrix).astype(np.float64);actual=matrix.sum(axis=1);predicted=matrix.sum(axis=0)
    p=np.divide(tp,predicted,out=np.zeros_like(tp),where=predicted!=0)
    r=np.divide(tp,actual,out=np.zeros_like(tp),where=actual!=0)
    f=np.divide(2*p*r,p+r,out=np.zeros_like(tp),where=(p+r)!=0)
    total=actual.sum()
    if not total:raise ValueError("No evaluation rows")
    weights=actual/total
    return {"accuracy":float(tp.sum()/total),"macro_precision":float(p.mean()),"macro_recall":float(r.mean()),
            "macro_f1":float(f.mean()),"weighted_precision":float(p@weights),"weighted_recall":float(r@weights),
            "weighted_f1":float(f@weights)},{"precision":p,"recall":r,"f1":f,"support":actual}


def evaluate(model,x,y,batch_size=1024,return_predictions=False):
    y=class_indices(y,model.layer_sizes[-1])
    if len(x)!=len(y) or not len(y) or batch_size<1:raise ValueError("Invalid evaluation arrays")
    started=time.perf_counter()
    matrix=np.zeros((model.layer_sizes[-1],model.layer_sizes[-1]),dtype=np.int64)
    loss_sum=0.;all_prob=[];all_pred=[]
    for start in range(0,len(y),batch_size):
        yy=y[start:start+batch_size];logp=log_softmax(model.forward_logits(x[start:start+batch_size]))
        if not np.isfinite(logp).all():raise FloatingPointError("Nonfinite evaluation output")
        loss_sum-=float(logp[np.arange(len(yy)),yy].sum(dtype=np.float64))
        pred=logp.argmax(axis=1)
        np.add.at(matrix,(yy,pred),1)
        if return_predictions:
            all_prob.append(np.exp(logp));all_pred.append(pred)
    metrics,per_class=metrics_from_confusion(matrix)
    metrics["loss"]=loss_sum/len(y);metrics["evaluation_seconds"]=time.perf_counter()-started
    return metrics,matrix,per_class,(np.concatenate(all_pred) if return_predictions else None),(
        np.concatenate(all_prob) if return_predictions else None)


def make_history_row(epoch,update_count,train_metrics,val_metrics,batch_loss,update_seconds,elapsed,learning_rate):
    row={"epoch":int(epoch),"parameter_updates":int(update_count),"mean_pre_update_batch_loss":batch_loss,
         "epoch_update_seconds":float(update_seconds),"cumulative_update_seconds":float(elapsed),
         "learning_rate":float(learning_rate)}
    for prefix,data in (("train",train_metrics),("validation",val_metrics)):
        for k,v in data.items():row[f"{prefix}_{k}"]=v
    return row


def train_network(model,optimizer,x_train,y_train,x_val,y_val,epochs=50,batch_size=128,
                  shuffle_seed=43,evaluation_batch_size=1024,resume=None,checkpoint_callback=None,
                  progress=None):
    """Train fixed epochs; select best val Macro F1 without early stopping.

    The optimizer supplies step(), state_dict(), load_state_dict(), updates,
    learning_rate. Phase 7 can use the same loop with other update rules.
    """
    if epochs<1 or batch_size<1:raise ValueError("Positive epoch and batch counts required")
    rng=np.random.default_rng(shuffle_seed)
    if resume is None:
        t=evaluate(model,x_train,y_train,evaluation_batch_size)[0]
        v=evaluate(model,x_val,y_val,evaluation_batch_size)[0]
        history=[make_history_row(0,optimizer.updates,t,v,None,0,0,optimizer.learning_rate)]
        best_state=model.state_dict();best_epoch=0;best_key=(v["macro_f1"],-v["loss"])
        start_epoch=1;elapsed=0.
        if progress:progress(history[-1])
    else:
        model.load_state_dict(resume["current_state"]);optimizer.load_state_dict(resume["optimizer_state"])
        rng.bit_generator.state=resume["rng_state"]
        history=list(resume["history"]);best_state=resume["best_state"];best_epoch=int(resume["best_epoch"])
        if not history or history[-1]["epoch"]>=epochs+1 or history[-1]["parameter_updates"]!=optimizer.updates:
            raise ValueError("Resume state inconsistency")
        best_key=(history[best_epoch]["validation_macro_f1"],-history[best_epoch]["validation_loss"])
        start_epoch=int(history[-1]["epoch"])+1;elapsed=float(history[-1]["cumulative_update_seconds"])
    for epoch in range(start_epoch,epochs+1):
        start=time.perf_counter();sum_loss=0.
        for idx in minibatches(len(x_train),batch_size,rng):
            loss,grads=model.loss_and_gradients(x_train[idx],y_train[idx])
            if not np.isfinite(loss):raise FloatingPointError(f"Nonfinite batch loss in epoch {epoch}")
            optimizer.step(model.parameters(),grads)
            sum_loss+=loss*len(idx)
        update_time=time.perf_counter()-start;elapsed+=update_time
        t=evaluate(model,x_train,y_train,evaluation_batch_size)[0]
        v=evaluate(model,x_val,y_val,evaluation_batch_size)[0]
        row=make_history_row(epoch,optimizer.updates,t,v,sum_loss/len(x_train),update_time,elapsed,optimizer.learning_rate)
        history.append(row)
        key=(v["macro_f1"],-v["loss"])
        if key>best_key:
            best_key=key;best_epoch=epoch;best_state=model.state_dict()
        state={"current_state":model.state_dict(),"best_state":best_state,"best_epoch":best_epoch,
               "optimizer_state":optimizer.state_dict(),"rng_state":rng.bit_generator.state,"history":history}
        if checkpoint_callback:checkpoint_callback(state)
        if progress:progress(row)
    return {"history":history,"best_state":best_state,"best_epoch":best_epoch,"final_state":model.state_dict(),
            "optimizer_state":optimizer.state_dict(),"rng_state":rng.bit_generator.state}
