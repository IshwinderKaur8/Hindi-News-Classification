"""NumPy-only optimizers for the UCS551 scratch network.

The original Phase 6 GradientDescent is reused for all three batch regimes.
Batch size changes the gradient's sample set, not its update equation.
Stateful optimizers implement their own recurrences; no framework optimizer.
"""
from __future__ import annotations
import numpy as np
from src.optimizers import GradientDescent

OPTIMIZER_IDS = ("batch_gd", "sgd", "mini_batch_gd", "momentum", "rmsprop", "adam")


class StatefulOptimizer:
    kind = ""
    buffer_names = ()

    def __init__(self, learning_rate, **hyperparameters):
        self.learning_rate=float(learning_rate)
        if not np.isfinite(self.learning_rate) or self.learning_rate<=0:
            raise ValueError("Learning rate must be finite and positive")
        self.hyperparameters={k:float(v) for k,v in hyperparameters.items()}
        for k,v in self.hyperparameters.items():
            if not np.isfinite(v) or not (v>0 if k=="epsilon" else 0<=v<1):
                raise ValueError(f"Invalid optimizer hyperparameter: {k}")
        self.updates=0
        self.buffers={name:{} for name in self.buffer_names}

    def step(self, parameters, gradients):
        if set(parameters)!=set(gradients) or not parameters:
            raise ValueError("Mismatched parameter and gradient keys")
        for k,p in parameters.items():
            g=gradients[k]
            if p.shape!=g.shape or not np.isfinite(g).all():
                raise FloatingPointError(f"Invalid gradient {k}")
        for buffer in self.buffers.values():
            if not buffer:
                buffer.update({k:np.zeros_like(p) for k,p in parameters.items()})
            if set(buffer)!=set(parameters) or any(buffer[k].shape!=p.shape or buffer[k].dtype!=p.dtype for k,p in parameters.items()):
                raise ValueError("Optimizer buffer incompatible with network")
        next_update=self.updates+1
        for k,p in parameters.items():
            self._update(k,p,gradients[k],next_update)
        if any(not np.isfinite(p).all() for p in parameters.values()) or any(
            not np.isfinite(b).all() for v in self.buffers.values() for b in v.values()):
            raise FloatingPointError("Nonfinite optimizer state/parameter")
        self.updates=next_update

    def state_dict(self):
        return {"type":self.kind,"learning_rate":self.learning_rate,
                "hyperparameters":dict(self.hyperparameters),"updates":self.updates,
                "buffers":{n:{k:a.copy() for k,a in b.items()} for n,b in self.buffers.items()}}

    def load_state_dict(self,state):
        updates=state["updates"]
        if (state["type"]!=self.kind or state["learning_rate"]!=self.learning_rate
                or state["hyperparameters"]!=self.hyperparameters or not isinstance(updates,int)
                or updates<0 or set(state["buffers"])!=set(self.buffer_names)):
            raise ValueError("Optimizer checkpoint configuration mismatch")
        new={}
        for name,buffer in state["buffers"].items():
            if bool(buffer)!=(updates>0) or any(not np.isfinite(a).all() for a in buffer.values()):
                raise ValueError("Invalid optimizer checkpoint buffer")
            new[name]={k:a.copy() for k,a in buffer.items()}
        self.buffers=new
        self.updates=updates


class Momentum(StatefulOptimizer):
    kind="momentum"
    buffer_names=("velocity",)

    def __init__(self,learning_rate=.01,coefficient=.9):
        super().__init__(learning_rate,coefficient=coefficient)

    def _update(self,k,p,g,t):
        v=self.buffers["velocity"][k]
        v*=self.hyperparameters["coefficient"]
        v-=self.learning_rate*g
        p+=v


class RMSProp(StatefulOptimizer):
    kind="rmsprop"
    buffer_names=("square",)

    def __init__(self,learning_rate=.001,rho=.9,epsilon=1e-8):
        super().__init__(learning_rate,rho=rho,epsilon=epsilon)

    def _update(self,k,p,g,t):
        rho=self.hyperparameters["rho"];eps=self.hyperparameters["epsilon"]
        s=self.buffers["square"][k]
        s*=rho;s+=(1-rho)*np.square(g)
        p-=self.learning_rate*g/(np.sqrt(s)+eps)


class Adam(StatefulOptimizer):
    kind="adam"
    buffer_names=("first","second")

    def __init__(self,learning_rate=.001,beta1=.9,beta2=.999,epsilon=1e-8):
        super().__init__(learning_rate,beta1=beta1,beta2=beta2,epsilon=epsilon)

    def _update(self,k,p,g,t):
        b1=self.hyperparameters["beta1"];b2=self.hyperparameters["beta2"];eps=self.hyperparameters["epsilon"]
        m=self.buffers["first"][k];v=self.buffers["second"][k]
        m*=b1;m+=(1-b1)*g
        v*=b2;v+=(1-b2)*np.square(g)
        m_hat=m/(1-b1**t);v_hat=v/(1-b2**t)
        p-=self.learning_rate*m_hat/(np.sqrt(v_hat)+eps)


def make_optimizer(name, learning_rate, **hyperparameters):
    """Factory for future tuning; the three GD variants share the Phase 6 rule."""
    if name in OPTIMIZER_IDS[:3]:
        if hyperparameters:raise ValueError("Plain GD has no extra hyperparameters")
        return GradientDescent(learning_rate)
    cls={"momentum":Momentum,"rmsprop":RMSProp,"adam":Adam}.get(name)
    if cls is None:raise ValueError(f"Unknown optimizer: {name}")
    return cls(learning_rate,**hyperparameters)


def experiment_configs(n_train, mini_batch, baseline_lr, common_lr=None):
    """Predeclared settings, not tuned on validation/test data."""
    if n_train<1 or mini_batch<1:raise ValueError("Positive sample/batch size required")
    def spec(name,batch,lr,**extra):
        return {"optimizer":name,"batch_size":int(batch),
                "learning_rate":float(lr if common_lr is None else common_lr),
                "hyperparameters":extra}
    return [
        spec("batch_gd",n_train,baseline_lr),
        spec("sgd",1,.001),
        spec("mini_batch_gd",mini_batch,baseline_lr),
        spec("momentum",mini_batch,baseline_lr,coefficient=.9),
        spec("rmsprop",mini_batch,.001,rho=.9,epsilon=1e-8),
        spec("adam",mini_batch,.001,beta1=.9,beta2=.999,epsilon=1e-8),
    ]
