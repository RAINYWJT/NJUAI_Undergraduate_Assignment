"""Scheduler module"""
import needle as ndl
import numpy as np

class Scheduler:
    def __init__(self, optimizer):
        self.optimizer = optimizer

    def step(self):
        raise NotImplementedError()

    def get_lr(self):
        return self.optimizer.lr


class StepDecay(Scheduler):
    def __init__(self, optimizer, step_size, gamma=0.1):
        super().__init__(optimizer)
        self.step_size = step_size
        self.gamma = gamma
        self.last_epoch = 0

    def step(self):
        self.last_epoch += 1
        if self.last_epoch % self.step_size == 0:
            self.optimizer.lr *= self.gamma

class LinearWarmUp(Scheduler):
    def __init__(self, optimizer, warmup_epochs, initial_lr, target_lr):
        super().__init__(optimizer)
        self.warmup_epochs = warmup_epochs
        self.initial_lr = initial_lr
        self.target_lr = target_lr
        self.current_epoch = 0
        self.optimizer.lr = initial_lr

    def step(self):
        self.current_epoch += 1
        if self.current_epoch <= self.warmup_epochs:
            ratio = self.current_epoch / self.warmup_epochs
            self.optimizer.lr = self.initial_lr + (self.target_lr - self.initial_lr) * ratio


class CosineDecayWithWarmRestarts(Scheduler):
    def __init__(self, optimizer, initial_lr=0.1, T_0=10, T_mult=2):
        super().__init__(optimizer)
        self.initial_lr = initial_lr
        self.T_0 = T_0 
        self.T_mult = T_mult 
        self.current_epoch = 0
        self.T_cur = 0 
        self.current_T = T_0 
        self.cycle = 0 

    def step(self):
        self.current_epoch += 1
        self.T_cur += 1
        self.optimizer.lr = self.initial_lr * 0.5 * (1 + np.cos(np.pi * self.T_cur / self.current_T))
        # print(self.T_cur)
        
        if self.T_cur >= self.current_T:
            self.cycle += 1
            self.T_cur = 0
            self.current_T = self.T_0 * (self.T_mult ** self.cycle)