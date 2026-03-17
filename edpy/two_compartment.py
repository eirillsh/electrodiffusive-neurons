import numpy as np


class TwoCompartment:
    def __init__(self, soma, dendrite, cross_section, dx=6.67e-4, path=None):
        self.soma = soma
        self.dendrite = dendrite
        self.cross_section = cross_section
        self.dx = dx
        if path is not None:
            self.load_state(path)

    def Q(self):
        return self.soma.Q() + self.dendrite.Q()

    def diffusion(self):
        return self.dendrite.diffusion(self.soma, self.dx)*self.cross_section

    def electric_drift(self):
        return self.dendrite.electric_drift(self.soma, self.dx)*self.cross_section

    def fluxes(self):
        return self.dendrite.fluxes(self.soma, self.dx)*self.cross_section

    def I_diff(self):
        return self.dendrite.I_diff(self.soma, self.dx)*self.cross_section

    def dVm(self):
        return (self.dendrite.Vm - self.soma.Vm)/self.dx

    def conductance(self):
        return self.dendrite.conductivity(self.soma)*self.cross_section

    def compute_potentials(self):
        raise NotImplementedError("compute_potentials not implemented.")

    def compartments(self):
        return (self.soma, self.dendrite)

    def number_of_variables(self):
        return (self.soma.number_of_variables, self.dendrite.number_of_variables)

    @property
    def distance(self):
        return self.dx

    def _path(self, path):
        if path.endswith(('/', '_')):
            return path
        else:
            return f"{path}_"

    def save_state(self, path):
        np.savez(f"{self._path(path)}soma.npz", **self.soma.as_dict())
        np.savez(f"{self._path(path)}dendrite.npz", **self.dendrite.as_dict())

    def load_state(self, path):  
        self.soma.set_values_from_dict(np.load(f"{self._path(path)}soma.npz"))
        self.dendrite.set_values_from_dict(np.load(f"{self._path(path)}dendrite.npz"))


class Neuron(TwoCompartment):
    # spiking thresholds
    V_th = -20e-3
    V_re = -40e-3

    def __init__(self, soma, dendrite, alpha=2, dx=6.67e-4, path=None):
        super().__init__(
            soma=soma, 
            dendrite=dendrite, 
            cross_section=alpha*0.5*(soma.membrane_area + dendrite.membrane_area), 
            dx=dx,
            path=path,
        )
        self.is_spiking = False
        self.spike_times = []

    def spike_check(self, t):
        if self.is_spiking:
            self.is_spiking = self.soma.Vm > self.V_re
        elif self.soma.Vm > self.V_th:
            self.is_spiking = True
            self.spike_times.insert(0, t)

    def latest_spike_time(self, t, delay):
        for ts in self.spike_times:
            if (ts + delay) <= t:
                return ts + delay
        return -np.inf

    def compute_potentials(self):
        self.soma.phi = self.soma.Vm + self.soma.ECS.phi
        self.dendrite.phi = self.dendrite.Vm + self.dendrite.ECS.phi



class ExtracellularSpace(TwoCompartment):
    def __init__(self, soma, dendrite, cross_section, dx=6.67e-4, path=None):
        super().__init__(
            soma=soma, 
            dendrite=dendrite, 
            cross_section=cross_section, 
            dx=dx,
            path=path,
        )
        self.neurons = []

    def add_neuron(self, neuron, expansion=0.5):
        '''Add neuron to extracellular space'''
        self.neurons.append(neuron)
        # update ECS volume and cross section
        self.soma.volume += neuron.soma.volume*expansion
        self.dendrite.volume += neuron.dendrite.volume*expansion
        self.cross_section += neuron.cross_section*expansion
        # connect neuron to ECS
        neuron.soma.ECS = self.soma
        neuron.dendrite.ECS = self.dendrite
        self.ensure_electroneutrality()

    def ensure_electroneutrality(self):
        Qs, Qd = 0, 0
        for neuron in self.neurons:
            Qs += neuron.soma.Vm*neuron.soma.Cm()
            Qd += neuron.dendrite.Vm*neuron.dendrite.Cm()
        self.soma.compute_X_from_charge(-Qs)
        self.dendrite.compute_X_from_charge(-Qd)

    def compute_potentials(self):
        numer = -self.I_diff()
        denom = self.conductance()/self.dx
        for neuron in self.neurons:
            sigma = neuron.conductance()
            numer += sigma*neuron.dVm() - neuron.I_diff()
            denom += sigma/neuron.dx
        self.soma.phi = numer/denom
        self.dendrite.phi = np.zeros_like(self.soma.phi)

    def _path(self, path):
        if path.endswith(('/', '_')) or not path:
            return f"{path}ECS_"
        else:
            return f"{path}_ECS_"