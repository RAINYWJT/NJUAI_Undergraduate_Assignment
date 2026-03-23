"""The module.
"""
from typing import List, Callable, Any
from needle.autograd import Tensor
from needle import ops
import needle.init as init
import numpy as np
from .nn_basic import Parameter, Module

class Conv(Module):
    """
    Multi-channel 2D convolutional layer
    IMPORTANT: Accepts inputs in NCHW format, outputs also in NCHW format
    Only supports padding=same
    No grouped convolution or dilation
    Only supports square kernels
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, bias=True, device=None, dtype="float32"):
        super().__init__()
        
        if isinstance(kernel_size, tuple):
            kernel_size = kernel_size[0]
        if isinstance(stride, tuple):
            stride = stride[0]
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.device = device
        self.dtype = dtype
        
        # Initialize weights using Kaiming initialization
        scale = 1.0 / (in_channels * kernel_size ** 2) ** 0.5
        self.weight = Parameter(
            init.rand(out_channels, in_channels, kernel_size, kernel_size, 
                    low=-scale, high=scale, device=device, dtype=dtype),
            requires_grad=True
        )
        
        if bias:
            self.bias = Parameter(
                init.rand(out_channels, low=-scale, high=scale, 
                         device=device, dtype=dtype),
                requires_grad=True
            )
        else:
            self.bias = None

    def forward(self, x: Tensor) -> Tensor:
        # Input shape: (N, C, H, W)
        
        # Calculate padding for "same" padding
        if self.stride == 1:
            padding = (self.kernel_size - 1) // 2
        else:
            # For stride > 1, we need to compute padding to maintain output size
            # This is a simplified approach for "same" padding
            padding = ((self.kernel_size - 1) // 2, (self.kernel_size - 1) // 2)
        
        # Perform the convolution operation
        out = ops.conv(x, self.weight, stride=self.stride, padding=padding)
        
        # Add bias if present
        if self.bias is not None:
            # Reshape bias to (1, out_channels, 1, 1) for broadcasting
            bias_reshaped = ops.reshape(self.bias, (1, self.out_channels, 1, 1))
            out = out + bias_reshaped
        
        return out