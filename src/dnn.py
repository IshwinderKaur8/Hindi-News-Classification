"""Fully connected neural network. Only NumPy and Python standard library."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

ACTIVATIONS=("sigmoid","tanh","relu","leaky_relu")
INITIALIZERS=("random","xavier","he")


def activation(z,name,alpha=.01):
    if name=="sigmoid":
        # Stable on large positive and negative logits.
        out=np.empty_like(z)
        positive=z>=0
        out[positive]=1/(1+np.exp(-z[positive]))
        exp=np.exp(z[~positive]); out[~positive]=exp/(1+exp)
        return out
    if name=="tanh":return np.tanh(z)
    if name=="relu":return np.maximum(z,0)
    if name=="leaky_relu":return np.where(z>=0,z,alpha*z)
    raise ValueError(f"Unknown activation {name}")


def activation_gradient(z,name,alpha=.01):
    if name=="sigmoid":
        a=activation(z,name,alpha); return a*(1-a)
    if name=="tanh":
        a=np.tanh(z); return 1-a*a
    if name=="relu":return (z>0).astype(z.dtype)
    if name=="leaky_relu":return np.where(z>=0,1.,alpha).astype(z.dtype,copy=False)
    raise ValueError(f"Unknown activation {name}")


def log_softmax(logits):
    logits=np.asarray(logits)
    if logits.ndim!=2 or logits.shape[0]==0 or logits.shape[1]<2:
        raise ValueError("Expected nonempty 2D multiclass logits")
    shifted=logits-logits.max(axis=1,keepdims=True)
    return shifted-np.log(np.exp(shifted).sum(axis=1,keepdims=True))


def softmax(logits):
    return np.exp(log_softmax(logits))


def class_indices(y,n_classes):
    y=np.asarray(y)
    if y.ndim==2:
        if y.shape[1]!=n_classes or not np.all((y==0)|(y==1)) or not np.all(y.sum(axis=1)==1):
            raise ValueError("Expected one-hot categorical labels")
        return y.argmax(axis=1).astype(np.int64)
    if y.ndim!=1 or not np.issubdtype(y.dtype,np.integer):
        raise ValueError("Expected integer class IDs or one-hot categorical labels")
    if len(y) and (y.min()<0 or y.max()>=n_classes):raise ValueError("Class ID out of range")
    return y.astype(np.int64,copy=False)


def categorical_cross_entropy(logits,y):
    """Stable mean CCE; logits are shifted before computing log probabilities."""
    y=class_indices(y,logits.shape[1])
    if len(y)!=len(logits):raise ValueError("Input/target row mismatch")
    return float(-log_softmax(logits)[np.arange(len(y)),y].mean(dtype=np.float64))


class DenseNeuralNetwork:
    """Configurable dense MLP with manual gradients and no autograd."""

    def __init__(self,layer_sizes,activation_name="relu",initializer="he",seed=42,
                 dtype="float32",input_scale=1.0,leaky_alpha=.01):
        self.layer_sizes=tuple(int(d) for d in layer_sizes)
        if len(self.layer_sizes)<2 or any(d<1 for d in self.layer_sizes) or self.layer_sizes[-1]<2:
            raise ValueError("Specify positive input/hidden sizes and at least two output classes")
        hidden=len(self.layer_sizes)-2
        if isinstance(activation_name,str):
            self.activations=(activation_name,)*hidden
        else:self.activations=tuple(activation_name)
        if len(self.activations)!=hidden or any(a not in ACTIVATIONS for a in self.activations):
            raise ValueError("Need one supported activation per hidden layer")
        if initializer not in INITIALIZERS:raise ValueError("Unknown initializer")
        self.initializer=initializer;self.seed=int(seed);self.dtype=np.dtype(dtype)
        if self.dtype not in (np.dtype("float32"),np.dtype("float64")):raise ValueError("Use float32 or float64")
        self.input_scale=float(input_scale);self.leaky_alpha=float(leaky_alpha)
        if not np.isfinite(self.input_scale) or self.input_scale<=0 or not 0<self.leaky_alpha<1:
            raise ValueError("Invalid input scale or leaky ReLU slope")
        self.rng=np.random.default_rng(self.seed)
        self._params={}
        for i,(fan_in,fan_out) in enumerate(zip(self.layer_sizes,self.layer_sizes[1:])):
            std={"random":.01,"xavier":np.sqrt(2/(fan_in+fan_out)),"he":np.sqrt(2/fan_in)}[initializer]
            self._params[f"W{i}"]=self.rng.normal(0,std,(fan_in,fan_out)).astype(self.dtype)
            self._params[f"b{i}"]=np.zeros(fan_out,dtype=self.dtype)
        self.n_layers=len(self.layer_sizes)-1

    def config(self):
        return {"layer_sizes":list(self.layer_sizes),"activation_name":list(self.activations),"initializer":self.initializer,
                "seed":self.seed,"dtype":self.dtype.name,"input_scale":self.input_scale,"leaky_alpha":self.leaky_alpha}

    def parameters(self):
        """Mutable parameter references for optimizer.step; do not reassign keys."""
        return self._params

    def parameter_count(self):
        return sum(a.size for a in self._params.values())

    def state_dict(self):
        return {k:v.copy() for k,v in self._params.items()}

    def load_state_dict(self,state):
        if set(state)!=set(self._params):raise ValueError("Unexpected parameter keys")
        for name,p in self._params.items():
            arr=np.asarray(state[name],dtype=self.dtype)
            if arr.shape!=p.shape or not np.isfinite(arr).all():raise ValueError(f"Invalid parameter {name}")
        for name,p in self._params.items():p[...] = state[name]
        return self

    def _input(self,x):
        x=np.asarray(x,dtype=self.dtype)
        if x.ndim!=2 or x.shape[1]!=self.layer_sizes[0] or len(x)==0:
            raise ValueError(f"Expected nonempty input of shape (n,{self.layer_sizes[0]})")
        return x

    def forward_logits(self,x,return_cache=False):
        a=self._input(x)*self.dtype.type(self.input_scale)
        inputs=[];preactivations=[]
        for i in range(self.n_layers):
            if return_cache:inputs.append(a)
            z=a@self._params[f"W{i}"]+self._params[f"b{i}"]
            if return_cache:preactivations.append(z)
            if i<self.n_layers-1:
                a=activation(z,self.activations[i],self.leaky_alpha)
        if return_cache:return z,(inputs,preactivations)
        return z

    def forward(self,x):
        return softmax(self.forward_logits(x))

    def loss(self,x,y):
        return categorical_cross_entropy(self.forward_logits(x),y)

    def loss_and_gradients(self,x,y):
        """Manual backpropagation: delta_L=(softmax(z_L)-one_hot(y))/B."""
        logits,(inputs,zs)=self.forward_logits(x,return_cache=True)
        y=class_indices(y,self.layer_sizes[-1])
        if len(y)!=len(logits):raise ValueError("Input/target row mismatch")
        logp=log_softmax(logits)
        loss=float(-logp[np.arange(len(y)),y].mean(dtype=np.float64))
        delta=np.exp(logp)
        delta[np.arange(len(y)),y]-=1
        delta/=len(y)
        grads={}
        for i in reversed(range(self.n_layers)):
            grads[f"W{i}"]=inputs[i].T@delta
            grads[f"b{i}"]=delta.sum(axis=0)
            if i:
                delta=(delta@self._params[f"W{i}"].T)*activation_gradient(zs[i-1],self.activations[i-1],self.leaky_alpha)
        return loss,grads

    def predict_proba(self,x,batch_size=1024):
        x=self._input(x)
        if batch_size<1:raise ValueError("batch_size must be positive")
        return np.concatenate([self.forward(x[start:start+batch_size]) for start in range(0,len(x),batch_size)],axis=0)

    def predict(self,x,batch_size=1024):
        return self.predict_proba(x,batch_size).argmax(axis=1)


def save_model(path,model,metadata=None,state=None):
    """Non-pickle NPZ checkpoint with explicit architecture and parameter names."""
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    arrays=model.state_dict() if state is None else state
    info={"format_version":1,"network":model.config(),"metadata":metadata or {}}
    temp=path.with_name(path.name+".tmp")
    with temp.open("wb") as f:
        np.savez_compressed(f,metadata_json=np.array(json.dumps(info,ensure_ascii=False,allow_nan=False)),**arrays)
    temp.replace(path)


def load_model(path):
    with np.load(path,allow_pickle=False) as f:
        info=json.loads(str(f["metadata_json"].item()))
        if info["format_version"]!=1:raise ValueError("Unsupported DNN format")
        model=DenseNeuralNetwork(**info["network"])
        model.load_state_dict({k:f[k] for k in f.files if k!="metadata_json"})
    return model,info["metadata"]


def finite_difference_check(model,x,y,epsilon=1e-6,relative_tol=2e-5,absolute_tol=1e-7):
    """Central differences on a tiny float64 network; preserve all weights."""
    if model.dtype!=np.dtype("float64"):raise ValueError("Use float64 for numerical gradient checking")
    _,analytic=model.loss_and_gradients(x,y)
    max_abs=0.;max_rel=0.;failures=0;checked=0
    for name,param in model.parameters().items():
        for idx in np.ndindex(param.shape):
            original=param[idx].copy()
            try:
                param[idx]=original+epsilon; plus=model.loss(x,y)
                param[idx]=original-epsilon; minus=model.loss(x,y)
            finally:param[idx]=original
            numeric=(plus-minus)/(2*epsilon); actual=float(analytic[name][idx])
            absolute=abs(numeric-actual)
            relative=absolute/max(1e-8,abs(numeric)+abs(actual))
            max_abs=max(max_abs,absolute);max_rel=max(max_rel,relative);checked+=1
            if not np.isfinite(absolute) or (absolute>absolute_tol and relative>relative_tol):failures+=1
    return {"parameters_checked":checked,"maximum_absolute_error":max_abs,"maximum_relative_error":max_rel,
            "failed_parameters":failures,"passed":failures==0,"epsilon":epsilon,
            "relative_tolerance":relative_tol,"absolute_tolerance":absolute_tol}


def gradient_check_suite():
    rng=np.random.default_rng(451)
    x=rng.normal(size=(5,4));y=np.array([0,1,2,0,1])
    results=[]
    for name in ACTIVATIONS:
        for init in INITIALIZERS:
            model=DenseNeuralNetwork([4,5,4,3],name,init,seed=39,dtype="float64")
            # Displace hidden biases in this diagnostic fixture to stay away
            # from nondifferentiable ReLU/leaky-ReLU kinks.
            for i in range(model.n_layers-1):
                model.parameters()[f"b{i}"][:] = np.linspace(-.13,.17,model.layer_sizes[i+1])
            results.append({"activation":name,"initializer":init,**finite_difference_check(model,x,y)})
    return results
