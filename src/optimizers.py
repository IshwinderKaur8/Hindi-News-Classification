"""Scratch gradient-descent update. Phase 7 adds stateful optimizers."""
import numpy as np

class GradientDescent:
    """Same update rule for batch GD, single-example SGD, and mini-batch GD."""
    def __init__(self,learning_rate=.01):
        self.learning_rate=float(learning_rate)
        if not np.isfinite(self.learning_rate) or self.learning_rate<=0:
            raise ValueError("Learning rate must be finite and positive")
        self.updates=0

    def step(self,parameters,gradients):
        if set(parameters)!=set(gradients):raise ValueError("Mismatched parameter and gradient keys")
        for name,p in parameters.items():
            g=gradients[name]
            if p.shape!=g.shape or not np.isfinite(g).all():raise FloatingPointError(f"Invalid gradient {name}")
        for name,p in parameters.items():
            p-=self.learning_rate*gradients[name]
        if any(not np.isfinite(p).all() for p in parameters.values()):raise FloatingPointError("Nonfinite updated parameter")
        self.updates+=1

    def state_dict(self):
        return {"type":"gradient_descent","learning_rate":self.learning_rate,"updates":self.updates}

    def load_state_dict(self,state):
        if state["type"]!="gradient_descent" or float(state["learning_rate"])!=self.learning_rate or int(state["updates"])<0:
            raise ValueError("Optimizer checkpoint configuration mismatch")
        self.updates=int(state["updates"])
