import numpy as np
from scipy.constants import physical_constants

from edpy.stimulus import Stimulus
from edpy.functions import *


class Compartment:
    '''Electrodiffusive cell-compartment.'''
    # Constants
    R = physical_constants["molar gas constant"][0] # [J/(mol K)]
    F = physical_constants["Faraday constant"][0]   # [C/mol]
    T = 309.14  # absolute temperature    [K]

    # Index of ion species
    _Na = 0 
    _K = 1
    _Cl = 2
    _Ca = 3
    _X = -1

    # Valency
    _z = np.empty((5, 1), dtype=int)
    _z[_Na] = 1
    _z[_K] = 1
    _z[_Cl] = -1
    _z[_Ca] = 2
    _z[_X] = -1
    _z.setflags(write=False)

    # Free diffusion constant [m^2/s]
    _D = np.zeros((5, 1))
    _D[_Na] = 1.33e-9
    _D[_K] = 1.96e-9
    _D[_Cl] = 2.03e-9
    _D[_Ca] = 0.71e-9
    _D[_X] = 0

    def __init__(self, volume, tortuosity, **initial_ion_concentrations):
        self.volume = volume  # Compartment volume [m^3]
        self.tortuosity = tortuosity
        self.gamma = np.ones(self._z.shape) # Fraction of free ions
        self.ion = np.full(self._z.shape, np.nan) # concentrations [mM]
        # initial concentrations
        idx = self.ion_map()
        for k0 in initial_ion_concentrations:
            self.ion[idx[k0]] = initial_ion_concentrations[k0]

    def fluxes(self, other, dx):
        '''Nernst-Planck.'''
        J_diff = self.diffusion(other, dx)
        J_drift = self.electric_drift(other, dx)
        return J_diff + J_drift

    def diffusion(self, other, dx):
        k1 = self.gamma*self.ion
        k2 = other.gamma*other.ion
        J = -self.D*(k1 - k2)/dx
        return J

    def electric_drift(self, other, dx):
        DFz = self.D*self.F*self.z
        RT = self.R*self.T
        k1 = self.gamma*self.ion
        k2 = other.gamma*other.ion
        J = -DFz/RT*(k1 + k2)/2*(self.phi - other.phi)/dx
        return J

    def I_diff(self, other, dx):
        k1 = self.gamma*self.ion
        k2 = other.gamma*other.ion
        Dz = self.D*self.z
        return self.F/dx*np.sum(Dz*(k1 - k2), axis=0)

    def conductivity(self, other):
        Fz = self.F*self.z
        k1 = self.gamma*self.ion
        k2 = other.gamma*other.ion
        return np.sum(self.D*Fz*Fz*(k1 + k2)/2, axis=0)/(self.R*self.T)

    def Q(self):
        FV = self.F*self.volume
        return FV*np.sum(self.z*self.ion, axis=0)

    def compute_X_from_charge(self, Q):
        charge = np.sum(self.z[:-1]*self.ion[:-1], axis=0)
        self.ion[self._X] = charge - Q/(self.F*self.volume)
        return self.X
    
    @property
    def D(self):
        '''Diffusion constant [m^2/s]'''
        return self._D/(self.tortuosity*self.tortuosity)

    @property
    def z(self):
        '''Valency'''
        return self._z

    @property
    def Na(self):
        return self.ion[self._Na]

    @property
    def K(self):
        return self.ion[self._K]

    @property
    def Cl(self):
        return self.ion[self._Cl]

    @property
    def Ca(self):
        return self.ion[self._Ca]

    @property
    def X(self):
        return self.ion[self._X]

    def get_variables(self):
        variables = np.empty(self.number_of_variables)
        variables[:self.number_of_ions] = self.ion[:self.number_of_ions, -1]
        return variables

    def update_variables(self, variables):
        self.ion[:self.number_of_ions] = variables

    @property
    def number_of_variables(self):
        return self.number_of_ions

    @classmethod
    def ion_map(cls):
        idx = {}
        idx['Na'] = cls._Na
        idx['K'] = cls._K
        idx['Cl'] = cls._Cl
        idx['Ca'] = cls._Ca
        idx['X'] = cls._X
        return idx

    @classmethod
    def variable_names(cls):
        return list(cls.ion_map().keys())

    def as_dict(self):
        data = {}
        ion_map = self.ion_map()
        for species in ion_map:
            data[species] = self.ion[ion_map[species]]
        return data

    def set_values_from_dict(self, data):
        ion_map = self.ion_map()
        for species in ion_map:
            self.ion[ion_map[species]] = data[species]

    @property
    def number_of_ions(self):
        '''Number of ion concentrations to be calculated.'''
        return 4


class Cell(Compartment):
    '''Passive cell compartment with homeostatic mechanisms.'''
    def __init__(self, 
            ECS,
            Vm,
            volume=1437e-18, 
            membrane_area=616e-12, 
            tortuosity=3.2, 
            cm=3e-2,
            **initial_ion_concentrations,
        ):
        super().__init__(volume=volume, tortuosity=tortuosity, **initial_ion_concentrations)
        self.ECS = ECS # Extracellular space
        self.Vm = Vm # Membrane potential [V]
        self.membrane_area = membrane_area # Membrane area [m^2]
        self.cm = cm  # F/m^2
        self.I_stim = Stimulus.no_current() # Default no stimulus
        self.compute_X_from_charge()
        self.E = np.full(self.z.shape, np.nan) # reversal_potentials
        
        # leak conductances [S/m^2] to be determined:
        self.g = {}
        for k in self.ion_map():
            self.g[f'{k}-leak'] = np.nan
        
        # Co-transporters:
        self.U = {}
        self.U['kcc2'] = 7e-7
        self.U['nkcc1'] = 2.33e-7
        
        # Na/K pump:
        self.f = Sigmoid(c=1, x0=16, tau=1)
        self.pump_Na = Sigmoid(c=1.87e-6, x0=25, tau=3)
        self.pump_K = Sigmoid(c=1, x0=3.5, tau=1)
        
        # active channels:
        self.gating_variables = np.empty((self.number_of_gating_variables, 1))
        self._setup_active_channels()

    def _setup_active_channels(self):
        pass

    def compute_X_from_charge(self):
        Q = self.Vm*self.Cm()
        return super().compute_X_from_charge(Q=Q)

    def compute_reversal_potentials(self):
        Fz = self.F*self.z
        RT = self.R*self.T
        ke = self.ECS.gamma*self.ECS.ion
        ki = self.gamma*self.ion
        self.E = RT/Fz*np.log(ke/ki)
        return self.E

    def membrane_fluxes(self, t):
        raise NotImplementedError(f"'membrane_fluxes(t)' not implemented in {type(self)}.")

    def J_stim(self, t):
        J = np.zeros((self.number_of_ions, self.ion.shape[1]))
        Fz = self.F*self.z[self._K]
        J[self._K] = self.I_stim(t)/Fz
        return J

    def j_Na(self):
        Fz = self.F*self.z[self._Na]
        return self.g['Na-leak']*(self.Vm - self.E[self._Na])/Fz

    def j_K(self):
        Fz = self.F*self.z[self._K]
        return self.g['K-leak']*(self.Vm - self.E[self._K])/Fz

    def j_Cl(self):
        Fz = self.F*self.z[self._Cl]
        return self.g['Cl-leak']*(self.Vm - self.E[self._Cl])/Fz

    def j_Ca(self):
        Fz = self.F*self.z[self._Ca]
        return self.g['Ca-leak']*(self.Vm - self.E[self._Ca])/Fz

    def j_kcc2(self):
        K_ = self.K/self.ECS.K
        Cl_ = self.Cl/self.ECS.Cl
        return self.U['kcc2']*np.log(K_*Cl_)

    def j_nkcc1(self):
        f = self.f(self.ECS.K)
        K_ = self.K/self.ECS.K
        Na_ = self.Na/self.ECS.Na
        Cl_ = self.Cl/self.ECS.Cl
        return self.U['nkcc1']*f*(np.log(K_*Cl_) + np.log(Na_*Cl_))

    def j_pump(self):
        return self.pump_Na(self.Na)*self.pump_K(self.ECS.K)

    def Cm(self):
        return self.cm*self.membrane_area

    def dxdt(self):
        '''Passive, no gating variables.'''
        dxdt = np.zeros((self.number_of_gating_variables, self.ion.shape[1]))
        return dxdt

    @property
    def rho(self):
        return self.pump_Na.c

    @rho.setter
    def rho(self, rho):
        self.pump_Na.c = rho

    def get_variables(self):
        variables = super().get_variables()
        variables[self.number_of_ions:] = self.gating_variables[:, -1]
        return variables

    def update_variables(self, variables):
        self.ion[:self.number_of_ions] = variables[:self.number_of_ions]
        self.gating_variables[:] = variables[self.number_of_ions:]
        self.Vm = self.Q()/self.Cm()

    def as_dict(self):
        data = super().as_dict()
        idx = self.gating_variable_map()
        for x in idx:
            data[x] = self.gating_variables[idx[x]]
        data["Vm"] = self.Vm
        return data

    def set_values_from_dict(self, data):
        super().set_values_from_dict(data)
        idx = self.gating_variable_map()
        for x in idx:
            self.gating_variables[idx[x]] = data[x]
        self.Vm = data["Vm"]
        if np.isnan(self.X).any():
            self.compute_X_from_charge()

    @property
    def number_of_gating_variables(self):
        return 0

    @property
    def number_of_variables(self):
        return self.number_of_ions + self.number_of_gating_variables

    def is_active(self):
        return self.number_of_gating_variables > 0

    @classmethod
    def gating_variable_map(cls):
        return {}

    @classmethod
    def variable_names(cls):
        k = list(cls.ion_map().keys())
        x = list(cls.gating_variable_map().keys())
        return k + x


    def turn_off_ionic_effects(self, fix_ki=False):
        '''Fix ionic concentrations over the transmembrane currents'''
        membrane_fluxes = self.membrane_fluxes

        # ignore changes in first three species (Na, K, Cl)
        Ne = 3
        Ni = Ne if fix_ki else 0
        
        ke0 = self.ECS.ion[:Ne].copy()
        ki0 = self.ion[:Ni].copy()

        def ionic_effects_off(t):             
            ke = self.ECS.ion[:Ne].copy()
            ki = self.ion[:Ni].copy()
            self.ECS.ion[:Ne] = ke0
            self.ion[:Ni] = ki0
            Jm = membrane_fluxes(t)
            self.ECS.ion[:Ne] = ke
            self.ion[:Ni] = ki
            return Jm

        self.membrane_fluxes = ionic_effects_off



# Remove Calcium from the standard electro-diffusive framework.
no_Ca_mask = np.full(len(Compartment._z), True, dtype=bool)
no_Ca_mask[Compartment._Ca] = False

class NoCalcium:
    '''Inherit first in line to remove Calcium from the standard electro-diffusive framework.'''
    _Ca = NotImplemented
    _z = Compartment._z[no_Ca_mask]
    _z.setflags(write=False)
    _D = Compartment._D[no_Ca_mask]
    
    @classmethod
    def ion_map(cls):
        idx = {}
        idx['Na'] = cls._Na
        idx['K'] = cls._K
        idx['Cl'] = cls._Cl
        idx['X'] = cls._X
        return idx
        
    @property
    def Ca(self):
        raise AttributeError(f"{type(self)} Compartment has no attribute 'Ca'.")

    @property
    def number_of_ions(self):
        '''Number of ion concentrations to be calculated.'''
        return 3