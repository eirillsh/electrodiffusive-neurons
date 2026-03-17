import numpy as np
import time
from scipy.integrate import solve_ivp


from edpy import hodgkin_huxley, pinsky_rinzel, two_compartment, solver


class edNN:
    '''Network for two-compartment ECS and neurons.'''
    def __init__(self, ECS):
        self.ECS = ECS
        # store all compartments
        self.compartments = self.ECS.compartments()
        self.map = (0, *np.cumsum(self.ECS.number_of_variables()))

    def add_neuron(self, neuron, ECS_expansion=0.5):
        self.ECS.add_neuron(neuron, expansion=ECS_expansion)
        self.compartments += neuron.compartments()
        self.map += tuple(self.map[-1] + np.cumsum(neuron.number_of_variables()))

    def Q(self):
        Q = self.ECS.Q()
        for neuron in self.neurons:
            Q += neuron.Q()
        return Q

    def dVdt(self, t, V):
        '''Time derivative of concentrations and gating variables'''
        ECS = self.ECS
        shape = (self.map[-1], 1)
        
        # update variables and compute potentials
        self._update_variables(V.reshape(shape))
        
        # derivatives
        dVdt = np.empty(shape)
        # Flux between extracellular compartments
        Je = ECS.fluxes()[:-1]
        dVdt[self.map[0]:self.map[1]] = -Je/ECS.soma.volume # ECS by somas
        dVdt[self.map[1]:self.map[2]] = Je/ECS.dendrite.volume # ECS by dendrites

        # Flux inside neurons and over membrane
        for i, neuron in enumerate(self.ECS.neurons):
            soma, dend = neuron.soma, neuron.dendrite
            # calculate fluxes
            Ji = neuron.fluxes()[:-1]
            Jsm = soma.membrane_fluxes(t) 
            Jdm = dend.membrane_fluxes(t)
            # soma
            j = self.map[2*i + 2]
            k = j + soma.number_of_ions
            dVdt[j:k] = -(Jsm + Ji)/soma.volume
            dVdt[k:k+soma.number_of_gating_variables] = soma.dxdt()
            # dendrite
            j = self.map[2*i + 3]
            k = j + dend.number_of_ions
            dVdt[j:k] = (Ji - Jdm)/dend.volume
            dVdt[k:k+dend.number_of_gating_variables] = dend.dxdt()
            # ECS
            dVdt[self.map[0]:self.map[1]] += Jsm/ECS.soma.volume
            dVdt[self.map[1]:self.map[2]] += Jdm/ECS.dendrite.volume
        return dVdt[:,0]

    def _compute_potentials(self):
        self.ECS.compute_potentials()
        for neuron in self.ECS.neurons: 
            neuron.compute_potentials()
            # Spike check?? neuron.spike_check(t)

    def _initial_conditions(self):
        self._compute_potentials()
        V0 = [comp.get_variables() for comp in self.compartments]
        return np.concatenate(V0)

    def _update_variables(self, V):
        for i, comp in enumerate(self.compartments):
            comp.update_variables(V[self.map[i]:self.map[i+1]])
        self._compute_potentials()

    def _update_resized_variables(self, V):
        '''Create new empty arrays for new shape.'''
        Nt = V.shape[1]
        Nk = self.number_of_ions
        for comp in self.compartments:
            comp.ion = np.repeat(comp.ion[:, -1].reshape(-1, 1), Nt, axis=1)
        for comp in self.compartments[2:]:
            Nx = comp.number_of_gating_variables
            comp.gating_variables = np.empty((Nx, Nt))
        self._update_variables(V)

    def simulate(self, t_f, t_s=0, dt=5e-5, skip=2, method=None, **args):
        '''Use own solver, to not have adaptive time steps.'''
        if method is None:
            t, V = solver.RK4(
                    V0=self._initial_conditions(), 
                    dVdt=self.dVdt,
                    t_s=t_s, 
                    t_f=t_f,
                    dt=dt,
                    M=skip,
                    **args,
            )
        else:
            start_time = time.time()
            t = np.arange(t_s, t_f + dt, dt*skip)
            V = solve_ivp(
                fun=self.dVdt, 
                t_span=(t[0], t[-1]), 
                y0=self._initial_conditions(), 
                t_eval=t, 
                method=method, 
                max_step=dt,
            ).y
            print(solver.time_elapsed(start_time)) 
        return t, V

    def calibrate(self, dT=100, dt=1e-4, tol=1e-9, path="calibrated/", method="RK45"):
        '''Use scipy when calibrating.'''
        T = (0, dT) # range
        t = np.linspace(0, dT, 3) # time points to store 
        V0 = self._initial_conditions()
        E = np.linalg.norm(self.dVdt(0, V0))
        print(f"|dVdt| is {E:.2e}.")
        while E > tol:
            start_time = time.time()
            sol = solve_ivp(self.dVdt, T, V0, t_eval=t, method=method, max_step=dt)
            assert sol.success, "Solver terminated with Error."
            # save calibrated
            self.ECS.save_state(path)
            self.neurons[0].save_state(path)
            # make ready for new iteration
            V0 = sol.y[:, -1]
            E = np.linalg.norm(self.dVdt(0, V0))
            print(solver.time_elapsed(start_time) + f" |dVdt| is {E:.2e}.")        

    def load_state(self, path, unique_neurons=False):
        self.ECS.load_state(path)
        for n, neuron in enumerate(self.neurons):
            neuron.load_state(f"{path}_n={n:02}" if unique_neurons else path)
        self.ECS.ensure_electroneutrality()

    def save_state(self, path, unique_neurons=False):
        self.ECS.save_state(path)
        if unique_neurons:
            for n, neuron in enumerate(self.neurons):
                neuron.save_state(f"{path}_n={n:02}")
        else:
            neuron[0].save_state(parth)

    def __getitem__(self, idx):
        return self.ECS.neurons[idx]

    def __len__(self):
        '''Number of neurons.'''
        return len(self.ECS.neurons)

    @property
    def neurons(self):
        return self.ECS.neurons

    @property
    def number_of_ions(self):
        return self.ECS.soma.number_of_ions

    @property
    def number_of_neurons(self):
        '''Number of neurons.'''
        return len(self.ECS.neurons)


class edPR(edNN):
    def __init__(self, **ECS_args):
        super().__init__(
            ECS=two_compartment.ExtracellularSpace(
                soma=pinsky_rinzel.Extracellular(volume=0),
                dendrite=pinsky_rinzel.Extracellular(volume=0),
                cross_section=0,
                **ECS_args,
            )
        )

    def add_neuron(self, Vm=-68e-3, ECS_expansion=0.5, **neuron_args):
        '''Add standard edPR Neuron.'''        
        neuron = two_compartment.Neuron(
            soma=pinsky_rinzel.Soma(ECS=None, Vm=Vm),
            dendrite=pinsky_rinzel.Dendrite(ECS=None, Vm=Vm),
            **neuron_args,
        )
        super().add_neuron(
            neuron=neuron,
            ECS_expansion=ECS_expansion,
        )
        return neuron


class edHH(edNN):
    def __init__(self, **ECS_args):
        super().__init__(
            ECS=two_compartment.ExtracellularSpace(
                soma=hodgkin_huxley.Extracellular(volume=0),
                dendrite=hodgkin_huxley.Extracellular(volume=0),
                cross_section=0,
                **ECS_args,
            )
        )

    def add_neuron(self, Vm=-63e-3, ECS_expansion=0.5, **neuron_args):
        '''Add standard edHH Neuron.'''        
        neuron = two_compartment.Neuron(
            soma=hodgkin_huxley.Soma(ECS=None, Vm=Vm),
            dendrite=hodgkin_huxley.Dendrite(ECS=None, Vm=Vm),
            **neuron_args,
        )
        super().add_neuron(
            neuron=neuron,
            ECS_expansion=ECS_expansion,
        )
        return neuron