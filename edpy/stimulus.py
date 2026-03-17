import numpy as np


class Stimulus:
    '''Constant stimulus current'''
    def __init__(self, strength, t_on, t_off=np.inf):
        self.strength = strength
        self.t_on = t_on
        self.t_off = t_off

    def __call__(self, t):
        I = np.zeros_like(t, dtype=np.float64)
        I[self.is_on(t)] = self.strength
        return I

    def is_on(self, t):
        return np.logical_and(self.t_on <= t, t < self.t_off)

    def as_noisy(self, sigma, pRNG, noise_interval):
        noisy = Noisy(
            strength=self.strength, 
            sigma=sigma,
            pRNG=pRNG,
            noise_interval=noise_interval,
            t_on=self.t_on,
            t_off=self.t_off
        )
        return noisy

    @classmethod
    def no_current(cls):
        return cls(strength=0, t_on=np.nan)

    @classmethod
    def pulse(cls, strength, t_on, duration):
        self = cls(
            strength=strength,
            t_on=t_on,
            t_off=(t_on + duration),
        )
        return self


class Noisy(Stimulus):
    '''NOT VECTORIZED AND TIME MUST BE SEQUENTIAL.'''
    def __init__(self, strength, sigma, pRNG, noise_interval, t_on, t_off=np.inf):
        super().__init__(strength, t_on, t_off)
        self.sigma = sigma
        self._pRNG = pRNG
        self.noise_interval = noise_interval
        self.restart()
        
    def restart(self):
        self._interval_position = np.inf
        self._I = np.nan
        
    def draw_new(self, t):
        prev = self._interval_position
        self._interval_position = now = t % self.noise_interval
        return prev > now

    def __call__(self, t):
        if not self.is_on(t):
            return 0
        # decide if it's time to draw new number
        if self.draw_new(t):
            self._I = self._pRNG.normal(
            loc=self.strength, 
            scale=self.sigma,
            )
        return self._I

    @property
    def pRNG(self):
        return self._pRNG
