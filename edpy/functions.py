import numpy as np 


class GatingDerivative:
    '''Time-derivative of gating variable.'''
    def __init__(self, alpha, beta):
        self.alpha = alpha
        self.beta = beta

    def __call__(self, Vm, x):
        return self.alpha(Vm)*(1 - x) - self.beta(Vm)*x

    def steady_state(self, Vm):
        alpha = self.alpha(Vm)
        beta = self.beta(Vm)
        return alpha/(alpha + beta)



'''
        Collection of general functions for ion channels
'''

class Function:
    def __init__(self, c=1, x0=0, tau=1):
        self.c = c
        self.x0 = x0
        self.tau = tau

    def x(self, x):
        return x - self.x0

    def theta(self, x):
        return self.x(x)/self.tau

    def decay(self, x):
        return np.exp(-self.theta(x))


class Sigmoid(Function):
    '''f(x) = c/(1 + e^{-(x - x0)/tau).'''
    def __call__(self, x):
        return self.c/(1 + self.decay(x))


class Swish(Function):
    '''f(x) = c(x - x0)/(e^{-(x - x0)/tau} - 1).'''
    def __call__(self, x):
        return self.c*self.x(x)/(self.decay(x) - 1)


class Decay(Function):
    ''' f(x) = c exp(-(x - x0)/tau).'''
    def __call__(self, x):
        return self.c*self.decay(x)


class Min(Function):
    ''' f(x) = min{(x - x0)/gamma, c}'''
    def __call__(self, x):
        return np.minimum(self.theta(x), self.c)


class Piecewise:
    def __init__(self, f1, f2, x_th=0):
        self.f1 = f1
        self.f2 = f2
        self.x_th = x_th

    def __call__(self, x):
        y = np.zeros_like(x)
        true = np.less_equal(x, self.x_th)
        y[true] = self.f1(x)
        y[~true] = self.f2(x)
        return y
