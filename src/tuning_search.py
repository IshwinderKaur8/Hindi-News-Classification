"""Bounded, deterministic one-factor-at-a-time hyperparameter trials."""
from __future__ import annotations
import copy
from src.dnn import ACTIVATIONS, INITIALIZERS
from src.optimizer_algorithms import OPTIMIZER_IDS
from run_phase6 import digest

ELIGIBLE=("mini_batch_gd","momentum","rmsprop","adam")
REGULARIZERS=(
    ("l1_1e-5",{"l1":1e-5}),("l1_1e-4",{"l1":1e-4}),
    ("l2_1e-4",{"l2":1e-4}),("l2_1e-3",{"l2":1e-3}),
    ("dropout_0.10",{"dropout":.10}),("dropout_0.25",{"dropout":.25}),
    ("l2_dropout",{"l2":1e-4,"dropout":.25}),
    ("early_stopping",{"early_stopping":True}),
    ("l2_dropout_early_stopping",{"l2":1e-4,"dropout":.25,"early_stopping":True}),
)

def score_key(row):
    return (-row["validation_macro_f1"],row["validation_loss"],row["parameter_count"],row["trial_id"])

def winner(rows):
    completed=[r for r in rows if r["status"]=="COMPLETE"]
    if not completed:raise ValueError("No completed candidates in search group")
    return min(completed,key=score_key)

def config_key(spec):
    return digest(spec)[:20]

def replace(base,**kwargs):
    result=copy.deepcopy(base);result.update(kwargs);return result

def anchor_config(p7):
    eligible=[r for r in p7["optimizer_experiments"] if r["optimizer"] in ELIGIBLE]
    row=min(eligible,key=lambda r:(-r["validation_macro_f1"],r["validation_loss"],r["optimizer"]))
    n=p7["network_config"];acts=n["activation_name"]
    if isinstance(acts,list) and len(set(acts))!=1:raise ValueError("Phase 8 requires uniform starting activation")
    return {"hidden":n["layer_sizes"][1:-1],"activation":acts[0] if isinstance(acts,list) else acts,
            "initializer":n["initializer"],"optimizer":row["optimizer"],"learning_rate":row["learning_rate"],
            "batch_size":row["batch_size"],"hyperparameters":dict(row["hyperparameters"])},row

def search_plan(anchor,p7):
    """Deduplicate identical networks, retain every factor label for exact plots.
    Depth is varied at fixed width 64; width is varied at fixed depth 3.
    Other factors start at the Phase 7 anchor. Optimizer uses its predeclared rate.
    """
    plan={};groups={}
    def add(group,value,spec):
        ident=config_key(spec)
        if ident in plan and plan[ident]!=spec:raise RuntimeError("Trial ID collision")
        plan[ident]=spec;groups.setdefault(group,[]).append({"value":str(value),"trial_id":ident})
    add("anchor","phase7",anchor)
    for depth in (1,2,3,4):add("depth",depth,replace(anchor,hidden=[64]*depth))
    for width in (16,32,64,128):add("width",width,replace(anchor,hidden=[width]*3))
    for a in ACTIVATIONS:add("activation",a,replace(anchor,activation=a))
    for init in INITIALIZERS:add("initialization",init,replace(anchor,initializer=init))
    for lr in (.1,.01,.001,.0001):add("learning_rate",lr,replace(anchor,learning_rate=lr))
    for batch in (16,32,64,128):add("batch_size",batch,replace(anchor,batch_size=batch))
    opt_configs={r["optimizer"]:r for r in p7["optimizer_configs"]}
    for opt in ELIGIBLE:
        cfg=opt_configs[opt]
        add("optimizer",opt,replace(anchor,optimizer=opt,learning_rate=cfg["learning_rate"],
                                    hyperparameters=cfg["hyperparameters"]))
    momentum=opt_configs["momentum"]
    for mu in (.8,.9,.99):
        add("momentum",mu,replace(anchor,optimizer="momentum",learning_rate=momentum["learning_rate"],
                                  hyperparameters={"coefficient":mu}))
    return plan,groups

def combined_candidate(anchor,groups,results):
    def group_best(group):
        candidates=[results[r["trial_id"]] for r in groups[group]]
        completed=[r for r in candidates if r["status"]=="COMPLETE"]
        return winner(completed)["spec"] if completed else anchor
    architecture=[results[r["trial_id"]] for group in ("anchor","depth","width") for r in groups[group]]
    arch=winner(architecture)["spec"]
    opts=[results[r["trial_id"]] for group in ("optimizer","momentum") for r in groups[group]]
    opt=winner(opts)["spec"]
    return replace(anchor,hidden=arch["hidden"],activation=group_best("activation")["activation"],
                   initializer=group_best("initialization")["initializer"],batch_size=group_best("batch_size")["batch_size"],
                   optimizer=opt["optimizer"],hyperparameters=opt["hyperparameters"],
                   learning_rate=group_best("learning_rate")["learning_rate"])
