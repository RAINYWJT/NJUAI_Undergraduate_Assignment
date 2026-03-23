"""Optimization module"""
import needle as ndl
import numpy as np
from needle.autograd import Tensor

class Optimizer:
    def __init__(self, params):
        self.params = params

    def step(self):
        raise NotImplementedError()

    def reset_grad(self):
        for p in self.params:
            p.grad = None

class SGD(Optimizer):
    def __init__(self, params, lr=0.01, momentum=0.0, weight_decay=0.0):
        super().__init__(params)
        self.lr = lr
        self.momentum = momentum
        self.u = {}
        self.weight_decay = weight_decay

    def step(self):
        for param in self.params:
            if param.grad is None:
                continue
                
            grad = param.grad.data
            # Apply weight decay
            if self.weight_decay != 0:
                grad = grad + self.weight_decay * param.data
                
            # Initialize momentum if needed
            if id(param) not in self.u:
                self.u[id(param)] = np.zeros_like(param.data)
                
            # Update momentum
            self.u[id(param)] = self.momentum * self.u[id(param)] + (1 - self.momentum) * grad
            
            # Update parameters
            param.data = param.data - self.lr * self.u[id(param)]

    def clip_grad_norm(self, max_norm=0.25):
        total_norm = 0
        for param in self.params:
            if param.grad is not None:
                total_norm += np.sum(param.grad.data ** 2)
        total_norm = np.sqrt(total_norm)
        
        clip_coef = max_norm / (total_norm + 1e-6)
        if clip_coef < 1:
            for param in self.params:
                if param.grad is not None:
                    param.grad.data = param.grad.data * clip_coef


class Adam(Optimizer):
    def __init__(
        self,
        params,
        lr=0.01,
        beta1=0.9,
        beta2=0.999,
        eps=1e-8,
        weight_decay=0.0,
    ):
        super().__init__(params)
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay
        self.t = 0

        self.m = {}  
        self.v = {} 

    def step(self):
        self.t += 1
        for param in self.params:
            if param.grad is None:
                continue
                
            grad = param.grad.data
            if self.weight_decay != 0:
                grad = grad + self.weight_decay * param.data
     
            if id(param) not in self.m:
                self.m[id(param)] = np.zeros_like(param.data)
                self.v[id(param)] = np.zeros_like(param.data)
                
            self.m[id(param)] = self.beta1 * self.m[id(param)] + (1 - self.beta1) * grad
            self.v[id(param)] = self.beta2 * self.v[id(param)] + (1 - self.beta2) * (grad ** 2)

            m_hat = self.m[id(param)] / (1 - self.beta1 ** self.t)
            v_hat = self.v[id(param)] / (1 - self.beta2 ** self.t)
            v_hat_np = v_hat.numpy()  
            sqrt_v_hat_np = np.sqrt(v_hat_np)
            sqrt_v_hat = Tensor(sqrt_v_hat_np, dtype=v_hat.dtype) 
            param.data = param.data - self.lr * m_hat / (sqrt_v_hat + self.eps)
           #  param.data = param.data - self.lr * m_hat / (v_hat.sqrt() + self.eps)