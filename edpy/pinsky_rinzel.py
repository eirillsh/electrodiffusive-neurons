import numpy as np

from edpy.electrodiffusion import Compartment, Cell
from edpy.functions import *


class Extracellular(Compartment):
    def __init__(self, volume):
        super().__init__(
            volume=volume, 
            tortuosity=1.6,
            Na=145,
            K=5,
            Ca=1.1,
            Cl=110,
        )


class PinskyRinzel(Cell):
    def __init__(self, ECS, Vm=-68e-3):
        super().__init__(
            ECS=ECS,
            Vm=Vm,
            volume=1437e-18, 
            membrane_area=616e-12, 
            tortuosity=3.2, 
            cm=3e-2,
            Na=15,
            K=140,
            Ca=0.01,
            Cl=4,
        )
        #Default leak conductances [S/m^2]
        self.g['Na-leak'] = 0.247
        self.g['K-leak'] = 0.5
        self.g['Cl-leak'] = 1.0
        self.g['Ca-leak'] = 0

        # Calcium:
        self.U['Ca-dec'] = 75
        self.gamma[self._Ca] = 0.01 # Fraction of free Calcium
        self.Ca_basal = 0.01

    def membrane_fluxes(self, t):
        J_ch = np.empty((self.number_of_ions, self.ion.shape[1]))
        j_pump = self.j_pump()
        j_nkcc1 = self.j_nkcc1()
        j_kcc2 = self.j_kcc2()
        j_Ca_dec = self.j_Ca_dec()
        self.compute_reversal_potentials()
        J_ch[self._Na] = self.j_Na() + 3*j_pump + j_nkcc1 - 2*j_Ca_dec
        J_ch[self._K] = self.j_K() - 2*j_pump + j_nkcc1 + j_kcc2
        J_ch[self._Cl] = self.j_Cl() + 2*j_nkcc1 + j_kcc2
        J_ch[self._Ca] = self.j_Ca() + j_Ca_dec
        return J_ch*self.membrane_area - self.J_stim(t)

    def j_Ca_dec(self):
        dCa = self.Ca - self.Ca_basal
        return self.U['Ca-dec']*dCa*self.volume/self.membrane_area


class Dendrite(PinskyRinzel):
    # index of gating variables
    _s = 0
    _c = 1
    _q = 2
    _p = 3 # called z originally

    def _setup_active_channels(self):
        self.g['Ca'] = 118
        alpha_s = Sigmoid(c=1600, x0=0.005, tau=1/72)
        beta_s = Swish(c=2e4, x0=-0.0089, tau=-0.005)
        self.dsdt = GatingDerivative(alpha_s, beta_s)
        p_inf = Sigmoid(x0=-0.03, tau=-0.001)
        self.dpdt = lambda Vm, p: p_inf(Vm) - p

        self.g['K-AHP'] = 8
        alpha_q = Min(c=10, x0=99.8e-6, tau=1/2e4)
        beta_q = lambda Vm: 1
        self.dqdt = GatingDerivative(alpha_q, beta_q)

        self.g['K-C'] = 150
        a, A = 0.05, -0.011
        b, B = 0.0535, 0.027
        f1 = Decay(c=52.7, x0=-(a*B + b*A)/(A + B), tau=A*B/(A + B))
        f2 = Decay(c=2000, x0=-b, tau=B)
        f3 = lambda x: f2(x) - f1(x)
        zero = lambda x: 0
        alpha_c = Piecewise(f1, f2, x_th=-0.01)
        beta_c = Piecewise(f3, zero, x_th=-0.01)
        self.dcdt = GatingDerivative(alpha_c, beta_c)
        self.chi = Min(c=1, x0=99.8e-6, tau=2.5e-4)

        # Default gating variables
        self.gating_variables[self._s] = 0.009
        self.gating_variables[self._c] = 0.007
        self.gating_variables[self._q] = 0.010
        self.gating_variables[self._p] = 1.0

    def j_K(self):
        Fz = self.F*self.z[self._K]
        Ca = self.gamma[self._Ca]*self.Ca
        g_C = self.g['K-C']*self.c*self.chi(Ca) 
        g_AHP = self.g['K-AHP']*self.q
        g_K = g_C + g_AHP + self.g['K-leak']
        return g_K*(self.Vm - self.E[self._K])/Fz

    def j_Ca(self):
        Fz = self.F*self.z[self._Ca]
        g_Ca = self.g['Ca']*self.s*self.s*self.p
        return g_Ca*(self.Vm - self.E[self._Ca])/Fz

    def dxdt(self):
        dxdt = np.empty((self.number_of_gating_variables, self.ion.shape[1]))
        Ca = self.gamma[self._Ca]*self.Ca
        dxdt[self._s] = self.dsdt(self.Vm, self.s) 
        dxdt[self._p] = self.dpdt(self.Vm, self.p) 
        dxdt[self._c] = self.dcdt(self.Vm, self.c)
        dxdt[self._q] = self.dqdt(Ca, self.q)
        return dxdt

    def gating_variable_map(self):
        x_map = {}
        x_map['s'] = self._s
        x_map['c'] = self._c
        x_map['q'] = self._q
        x_map['p'] = self._p
        return x_map

    @property
    def s(self):
        return self.gating_variables[self._s]

    @property
    def c(self):
        return self.gating_variables[self._c]

    @property
    def q(self):
        return self.gating_variables[self._q]

    @property
    def p(self):
        return self.gating_variables[self._p]

    @property
    def number_of_gating_variables(self):
        return 4


class Soma(PinskyRinzel):
    # index of gating variables
    _h = 0
    _n = 1

    def _setup_active_channels(self):
        self.g['Na'] = 300 
        alpha_m = Swish(c=-3.2e5, x0=-0.0469, tau=0.004)
        beta_m = Swish(c=2.8e5, x0=-0.0199, tau=-0.005)
        self.m = GatingDerivative(alpha_m, beta_m).steady_state
        alpha_h = Decay(c=128, x0=-0.043, tau=0.018)
        beta_h = Sigmoid(c=4000, x0=-0.02, tau=0.005)
        self.dhdt = GatingDerivative(alpha_h, beta_h)

        self.g['K-DR'] = 150
        alpha_n = Swish(c=-1.6e4, x0=-0.0249, tau=0.005)
        beta_n = Decay(c=250, x0=-0.04, tau=0.04)
        self.dndt = GatingDerivative(alpha_n, beta_n)

        # Default gating variables
        self.gating_variables[self._h]= 0.999
        self.gating_variables[self._n] = 0.001

    def j_Na(self):
        Fz = self.F*self.z[self._Na]
        m = self.m(self.Vm)
        g_Na = self.g['Na']*m*m*self.h + self.g['Na-leak']
        return g_Na*(self.Vm - self.E[self._Na])/Fz

    def j_K(self):
        Fz = self.F*self.z[self._K]
        g_K = self.g['K-DR']*self.n + self.g['K-leak']
        return g_K*(self.Vm - self.E[self._K])/Fz

    def dxdt(self):
        dxdt = np.empty((self.number_of_gating_variables, self.ion.shape[1]))
        dxdt[self._h] = self.dhdt(self.Vm, self.h)
        dxdt[self._n] = self.dndt(self.Vm, self.n)
        return dxdt

    @classmethod
    def gating_variable_map(cls):
        x_map = {}
        x_map['h'] = cls._h
        x_map['n'] = cls._n
        return x_map

    @property
    def h(self):
        return self.gating_variables[self._h]

    @property
    def n(self):
        return self.gating_variables[self._n]

    @property
    def number_of_gating_variables(self):
        return 2