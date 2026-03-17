import numpy as np

from edpy.electrodiffusion import Compartment, Cell, NoCalcium, GatingDerivative
from edpy.functions import *


class Extracellular(NoCalcium, Compartment):
    def __init__(self, volume):
        super().__init__(
            volume=volume,
            tortuosity=1.6,
            Na=145,
            K=5,
            Cl=110,
        )
 

class HodgkinHuxley(NoCalcium, Cell):
    def __init__(self, ECS, Vm=-63e-3):
        super().__init__(
            ECS=ECS,
            Vm=Vm,
            volume=1437e-18, 
            membrane_area=616e-12, 
            tortuosity=3.2, 
            cm=1e-2,
            Na=15,
            K=140,
            Cl=4,
        )
        # Leak conductance [S/m^2]
        self.g['Na-leak'] = 0.31
        self.g['K-leak'] = 0.5
        self.g['Cl-leak'] = 1.0

    def membrane_fluxes(self, t):
        J_ch = np.empty((self.number_of_ions, self.ion.shape[1]))
        j_pump = self.j_pump()
        j_nkcc1 = self.j_nkcc1()
        j_kcc2 = self.j_kcc2()
        self.compute_reversal_potentials()
        J_ch[self._Na] = self.j_Na() + 3*j_pump + j_nkcc1
        J_ch[self._K] = self.j_K() - 2*j_pump + j_nkcc1 + j_kcc2
        J_ch[self._Cl] = self.j_Cl() + 2*j_nkcc1 + j_kcc2
        return J_ch*self.membrane_area - self.J_stim(t)


class Dendrite(HodgkinHuxley):
    '''Passive dendrite'''
    pass


class Soma(HodgkinHuxley):
    # index of gating variables
    _n = 0
    _m = 1
    _h = 2
    
    def _setup_active_channels(self): 
        self.g['Na'] = 300
        self.g['K'] = 250

        alpha_m = Swish(c=-3.2e5, x0=-0.054, tau=0.004)
        beta_m = Swish(c=2.8e5, x0=-0.027, tau=-0.005)
        self.dmdt = GatingDerivative(alpha_m, beta_m)

        alpha_h = Decay(c=128, x0=-0.050, tau=0.018)
        beta_h = Sigmoid(c=4e3, x0=-0.027, tau=0.005)
        self.dhdt = GatingDerivative(alpha_h, beta_h)

        alpha_n = Swish(c=-3.2e4, x0=-0.052, tau=0.005)
        beta_n = Decay(c=500, x0=-0.057, tau=0.040)
        self.dndt = GatingDerivative(alpha_n, beta_n)

        # Default gating variables
        self.gating_variables[self._h]= 0.999
        self.gating_variables[self._n] = 0.001
        self.gating_variables[self._m] = self.dmdt.steady_state(self.Vm)
        
    def j_Na(self):
        Fz = self.F*self.z[self._Na]
        m, h = self.m, self.h
        g_Na = self.g['Na']*m*m*m*h + self.g['Na-leak']
        return g_Na*(self.Vm - self.E[self._Na])/Fz

    def j_K(self):
        Fz = self.F*self.z[self._K]
        n = self.n
        g_K = self.g['K']*n*n*n*n + self.g['K-leak']
        return g_K*(self.Vm - self.E[self._K])/Fz
    
    def dxdt(self):
        dxdt = np.empty((self.number_of_gating_variables, self.ion.shape[1]))
        dxdt[self._h] = self.dhdt(self.Vm, self.h)
        dxdt[self._n] = self.dndt(self.Vm, self.n)
        dxdt[self._m] = self.dmdt(self.Vm, self.m)
        return dxdt
    
    @classmethod
    def gating_variable_map(cls):
        idx = {}
        idx['h'] = cls._h
        idx['m'] = cls._m
        idx['n'] = cls._n
        return idx

    @property
    def h(self):
        return self.gating_variables[self._h]
    
    @property
    def m(self):
        return self.gating_variables[self._m]

    @property
    def n(self):
        return self.gating_variables[self._n]

    @property
    def number_of_gating_variables(self):
        return 3
