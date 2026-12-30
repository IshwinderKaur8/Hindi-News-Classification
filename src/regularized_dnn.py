"""Phase 8: NumPy L1/L2/inverted dropout. Existing inference format is unchanged."""
from __future__ import annotations
import numpy as np
from src.dnn import DenseNeuralNetwork, activation, activation_gradient, class_indices, log_softmax


class RegularizedNetwork(DenseNeuralNetwork):
    """Training-only regularizers. Base-class inference never applies dropout.

    Objective = mean categorical CE + l1*sum(abs(W)) + 0.5*l2*sum(W**2).
    Penalties exclude biases; coefficients are independent of the batch size.
    """
    def __init__(self, *args, l1=0., l2=0., dropout=0., dropout_seed=44, **kwargs):
        super().__init__(*args, **kwargs)
        self.l1=float(l1);self.l2=float(l2);self.dropout=float(dropout)
        if (not all(np.isfinite(x) for x in (self.l1,self.l2,self.dropout)) or
            self.l1<0 or self.l2<0 or not 0<=self.dropout<1):
            raise ValueError("Invalid regularization coefficients")
        self.dropout_rng=np.random.default_rng(dropout_seed)

    def penalty(self):
        total=0.
        for i in range(self.n_layers):
            w=self._params[f"W{i}"]
            if self.l1:total+=self.l1*float(np.abs(w).sum(dtype=np.float64))
            if self.l2:total+=.5*self.l2*float(np.square(w).sum(dtype=np.float64))
        return total

    def loss_and_gradients(self,x,y):
        # For no regularization, use the exact Phase 6 backpropagation path.
        if not (self.l1 or self.l2 or self.dropout):
            return super().loss_and_gradients(x,y)
        a=self._input(x)*self.dtype.type(self.input_scale)
        inputs=[];zs=[];masks=[]
        for i in range(self.n_layers):
            inputs.append(a)
            z=a@self._params[f"W{i}"]+self._params[f"b{i}"]
            zs.append(z)
            if i<self.n_layers-1:
                a=activation(z,self.activations[i],self.leaky_alpha)
                if self.dropout:
                    mask=(self.dropout_rng.random(a.shape)<(1-self.dropout)).astype(self.dtype)
                    mask/=self.dtype.type(1-self.dropout)
                    a=a*mask
                else:mask=None
                masks.append(mask)
        yi=class_indices(y,self.layer_sizes[-1])
        if len(yi)!=len(z):raise ValueError("Input/target row mismatch")
        logp=log_softmax(z)
        loss=float(-logp[np.arange(len(yi)),yi].mean(dtype=np.float64))+self.penalty()
        delta=np.exp(logp);delta[np.arange(len(yi)),yi]-=1;delta/=len(yi)
        grads={}
        for i in reversed(range(self.n_layers)):
            w=self._params[f"W{i}"]
            dw=inputs[i].T@delta
            if self.l1:dw+=self.l1*np.sign(w)  # zero chosen as subgradient at zero
            if self.l2:dw+=self.l2*w
            grads[f"W{i}"]=dw;grads[f"b{i}"]=delta.sum(axis=0)
            if i:
                delta=delta@w.T
                if masks[i-1] is not None:delta*=masks[i-1]
                delta*=activation_gradient(zs[i-1],self.activations[i-1],self.leaky_alpha)
        return loss,grads
