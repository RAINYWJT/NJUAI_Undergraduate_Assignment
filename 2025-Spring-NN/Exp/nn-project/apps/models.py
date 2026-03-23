import sys
sys.path.append('./python')
import needle as ndl
import needle.nn as nn
import math
import numpy as np
np.random.seed(0)


class ConvBatchNorm(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, device=None, dtype="float32"):
        self.conv2d = nn.Conv(
            in_channels=in_channels, 
            out_channels=out_channels, 
            kernel_size=kernel_size, 
            stride=stride, 
            device=device, 
            dtype=dtype,
        )
        self.bn = nn.BatchNorm2d(
            dim=out_channels,
            device=device, 
            dtype=dtype,
        )
        self.relu = nn.ReLU()

    def forward(self, x: ndl.Tensor):
        x = self.conv2d(x)
        x = self.bn(x)
        x = self.relu(x)
        return x


class ResNet9(nn.Module):
    def __init__(self, device=None, dtype="float32"):
        super().__init__()
        self.device = device
        self.dtype = dtype
        
        # First convolution block
        self.conv1 = ConvBatchNorm(3, 64, kernel_size=3, stride=1, device=device, dtype=dtype)
        self.conv2 = ConvBatchNorm(64, 128, kernel_size=3, stride=1, device=device, dtype=dtype)
        
        # First residual block
        self.res1_conv1 = ConvBatchNorm(128, 128, kernel_size=3, stride=1, device=device, dtype=dtype)
        self.res1_conv2 = ConvBatchNorm(128, 128, kernel_size=3, stride=1, device=device, dtype=dtype)
        
        # Second convolution block
        self.conv3 = ConvBatchNorm(128, 256, kernel_size=3, stride=1, device=device, dtype=dtype)
        self.conv4 = ConvBatchNorm(256, 512, kernel_size=3, stride=1, device=device, dtype=dtype)
        
        # Second residual block
        self.res2_conv1 = ConvBatchNorm(512, 512, kernel_size=3, stride=1, device=device, dtype=dtype)
        self.res2_conv2 = ConvBatchNorm(512, 512, kernel_size=3, stride=1, device=device, dtype=dtype)
        
        # Final layers
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.flatten = nn.Flatten()
        self.linear = nn.Linear(512, 10, device=device, dtype=dtype)

    def forward(self, x):
        # First convolution block
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.pool(x)
        
        # First residual block
        residual = x
        x = self.res1_conv1(x)
        x = self.res1_conv2(x)
        x += residual  # Skip connection
        
        # Second convolution block
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.pool(x)
        
        # Second residual block
        residual = x
        x = self.res2_conv1(x)
        x = self.res2_conv2(x)
        x += residual  # Skip connection
        
        # Final layers
        x = self.pool(x)
        x = self.flatten(x)
        x = self.linear(x)
        
        return x