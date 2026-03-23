"""The module.
"""
from typing import List, Callable, Any
from needle.autograd import Tensor
from needle import ops
from functools import reduce
import needle.init as init
import numpy as np


class Parameter(Tensor):
    """A special kind of tensor that represents parameters."""


def _unpack_params(value: object) -> List[Tensor]:
    if isinstance(value, Parameter):
        return [value]
    elif isinstance(value, Module):
        return value.parameters()
    elif isinstance(value, dict):
        params = []
        for k, v in value.items():
            params += _unpack_params(v)
        return params
    elif isinstance(value, (list, tuple)):
        params = []
        for v in value:
            params += _unpack_params(v)
        return params
    else:
        return []


def _child_modules(value: object) -> List["Module"]:
    if isinstance(value, Module):
        modules = [value]
        modules.extend(_child_modules(value.__dict__))
        return modules
    if isinstance(value, dict):
        modules = []
        for k, v in value.items():
            modules += _child_modules(v)
        return modules
    elif isinstance(value, (list, tuple)):
        modules = []
        for v in value:
            modules += _child_modules(v)
        return modules
    else:
        return []


class Module:
    def __init__(self):
        self.training = True

    def parameters(self) -> List[Tensor]:
        """Return the list of parameters in the module."""
        return _unpack_params(self.__dict__)

    def _children(self) -> List["Module"]:
        return _child_modules(self.__dict__)

    def eval(self):
        self.training = False
        for m in self._children():
            m.training = False

    def train(self):
        self.training = True
        for m in self._children():
            m.training = True

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)


class Identity(Module):
    def forward(self, x):
        return x


class Linear(Module):
    def __init__(
        self, in_features, out_features, bias=True
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        ### BEGIN YOUR SOLUTION
        self.weight = Parameter(
          init.kaiming_uniform(
            fan_in=in_features, 
            fan_out=out_features, 
          )
        )
        self.bias = Parameter(
          init.kaiming_uniform(
            fan_in=out_features,
            fan_out=1,
          ).reshape((1, out_features))
        ) if bias else None
        ### END YOUR SOLUTION

    def forward(self, X: Tensor) -> Tensor:
        ### BEGIN YOUR SOLUTION
        if self.weight.device != X.device:
            self.weight = Parameter(Tensor(self.weight.data, device=X.device))
        if self.bias:
            if self.bias.device != X.device:
                self.bias = Parameter(Tensor(self.bias.data, device=X.device))

        y = X @ self.weight # (n, out_features)
        if self.bias:
          y += ops.broadcast_to(self.bias, (*X.shape[:-1], self.out_features))
        
        return y
        ### END YOUR SOLUTION


class Flatten(Module):
    def forward(self, X):
        ### BEGIN YOUR SOLUTION
        flattened_dim = reduce(lambda a, b: a * b, X.shape[1:])
        return X.reshape((X.shape[0], flattened_dim))
        ### END YOUR SOLUTION


class ReLU(Module):
    def forward(self, x: Tensor) -> Tensor:
        ### BEGIN YOUR SOLUTION
        return ops.relu(x)
        ### END YOUR SOLUTION


class Sequential(Module):
    def __init__(self, *modules: List["Module"]):
        super().__init__()
        self.modules = modules

    def forward(self, x: Tensor) -> Tensor:
        for module in self.modules:
            x = module(x)
        return x


class SoftmaxLoss(Module):
      def forward(self, logits: Tensor, y: Tensor):
        #  print(type(logits), type(y))


        log_sum_exp = ops.logsumexp(logits, axes=(1,))
        log_sum_exp_reshaped = log_sum_exp.reshape((logits.shape[0], 1))
        log_probs = logits - ops.broadcast_to(log_sum_exp_reshaped, logits.shape)
        
        one_hot = init.one_hot(logits.shape[1], y)
        
        if one_hot.device != log_probs.device:
            one_hot = Parameter(Tensor(one_hot, device=log_probs.device))

        selected_log_probs = (log_probs * one_hot).sum(axes=(1,))
        batch_size = selected_log_probs.shape[0] 
        return (-selected_log_probs).sum() / batch_size
        
class CrossEntrophyLoss(Module):
    def forward(self,logits: Tensor, y: Tensor):
        return SoftmaxLoss()(logits, y)
        

class BinaryCrossEntropyLoss(Module):
    def forward(self, logits: Tensor, y: Tensor):
        one = ops.broadcast_to(Tensor(1.0, device=logits.device), logits.shape)
        exp_neg = ops.exp(-logits)  
        denominator = ops.add(one, exp_neg)  
        probs = ops.divide(one, denominator) 

        epsilon = ops.broadcast_to(Tensor(1e-12, device=probs.device), probs.shape)
        safe_probs = ops.add(probs, epsilon)
        
        term1 = ops.multiply(y, ops.log(safe_probs))
        term2 = ops.multiply(one - y, ops.log(one - safe_probs + epsilon))
        loss = - (term1 + term2) 
        
        sum_loss = ops.summation(loss)
        total_elements = 1
        for dim in loss.shape:
            total_elements *= dim
        mean_loss = ops.divide(sum_loss, total_elements)
        return mean_loss
    
class MSELoss(Module):
    def forward(self, input: Tensor, target: Tensor):
        squared_diff = (input - target) ** 2
        total_elements = 1
        for dim in squared_diff.shape:
            total_elements *= dim
        return ops.summation(squared_diff) / total_elements
        
class BatchNorm1d(Module):
    def __init__(self, dim, eps=1e-5, momentum=0.1, device=None, dtype="float32"):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.momentum = momentum
        
        # Trainable parameters
        self.weight = Parameter(init.ones(dim, device=device, dtype=dtype))
        self.bias = Parameter(init.zeros(dim, device=device, dtype=dtype))
        
        # Running statistics
        self.running_mean = init.zeros(dim, device=device, dtype=dtype)
        self.running_var = init.ones(dim, device=device, dtype=dtype)

    def forward(self, x: Tensor) -> Tensor:
        # Ensure parameters are on the same device as input
        if self.weight.device != x.device:
            self.weight = Parameter(Tensor(self.weight.data, device=x.device))
            self.bias = Parameter(Tensor(self.bias.data, device=x.device))
            self.running_mean = Tensor(self.running_mean.data, device=x.device)
            self.running_var = Tensor(self.running_var.data, device=x.device)

        if self.training:
            mean = (x.sum(axes=(0,))) / x.shape[0]
            x_centered = x - mean.broadcast_to(x.shape)
            var = (x_centered ** 2).sum(axes=(0,)) / x.shape[0]
            self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * mean
            self.running_var = (1 - self.momentum) * self.running_var + self.momentum * var
            x_hat = x_centered / ((var + self.eps) ** 0.5).broadcast_to(x.shape)
        else:
            x_hat = (x - self.running_mean.broadcast_to(x.shape)) / ((self.running_var + self.eps) ** 0.5).broadcast_to(x.shape)

        return self.weight.broadcast_to(x.shape) * x_hat + self.bias.broadcast_to(x.shape)

class BatchNorm2d(BatchNorm1d):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def forward(self, x: Tensor):
        # nchw -> nhcw -> nhwc
        s = x.shape
        _x = x.transpose((1, 2)).transpose((2, 3)).reshape((s[0] * s[2] * s[3], s[1]))
        y = super().forward(_x).reshape((s[0], s[2], s[3], s[1]))
        return y.transpose((2,3)).transpose((1,2))

### 

class LayerNorm1d(Module):
    def __init__(self, dim, eps=1e-5, device=None, dtype="float32"):
        super().__init__()
        self.dim = dim
        self.eps = eps
        
        # Initialize parameters with explicit device
        self.weight = Parameter(init.ones(dim, device=device, dtype=dtype))
        self.bias = Parameter(init.zeros(dim, device=device, dtype=dtype))

    def forward(self, x):
        if self.weight.device != x.device:
            self.weight = Parameter(Tensor(self.weight.data, device=x.device))
            self.bias = Parameter(Tensor(self.bias.data, device=x.device))
        mean = (x.sum(axes=(-1,))) / self.dim
        mean = mean.reshape((*x.shape[:-1], 1))  
        x_squared = x ** 2
        mean_x2 = (x_squared.sum(axes=(-1,)) / self.dim).reshape((*x.shape[:-1], 1))
        var = mean_x2 - (mean ** 2)
        
        inv_std = (var + self.eps) ** (-0.5)
        x_normalized = (x - mean.broadcast_to(x.shape)) * inv_std.broadcast_to(x.shape)

        return self.weight.broadcast_to(x.shape) * x_normalized + self.bias.broadcast_to(x.shape)
    

class Dropout(Module):
    def __init__(self, p=0.5):
        super().__init__()
        self.p = p

    def forward(self, x: Tensor) -> Tensor:
        if self.training:
            keep_prob = 1.0 - self.p
            # 将 keep_prob 转换为 Python 原生 float
            keep_prob_py = float(keep_prob)

            mask = init.randb(*x.shape, p=self.p, dtype = 'float32')
            
            # mask = init.randb(*x.shape, p=keep_prob_py)
            mask = mask / keep_prob_py  # 使用 Python 浮点数进行缩放

            mask = Parameter(Tensor(mask.data, device=x.device))
            return x * mask
        else:
            return x


class Residual(Module):
    def __init__(self, fn: Module):
        super().__init__()
        self.fn = fn

    def forward(self, x: Tensor) -> Tensor:
        return self.fn(x) + x
