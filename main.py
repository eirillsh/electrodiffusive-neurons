import argparse
import os
import numpy as np
import edpy


pA = 1e-12


def find_peaks(Vm, Vth):
    is_spiking = Vm > Vth
    div = np.where(np.diff(is_spiking))[0] + 1
    # edge cases:
    if is_spiking[0]:
        div = np.concatenate(([0], div), dtype=int)
    if is_spiking[-1]:
        div = np.concatenate((div, [len(Vm)]), dtype=int)
    spikes = [div[n] + np.argmax(Vm[div[n]:div[n+1]]) for n in range(0, len(div), 2)]
    return np.array(spikes, dtype=int)



class edSol:
    def __init__(self, 
            network,
            study_name, 
            dt=2e-5, 
            solver=None, 
            cal=None, 
            init=None, 
            t0=-5,
            fix_ke=False,
            fix_ki=False,
        ):
        self.network = network
        self.dt = dt
        self.solver = solver
        self.study_name = study_name
        if init is not None:
            network.load_state(init, unique_neurons=True)
        elif cal is None:
            edNN = type(network).__name__
            network.load_state(f"calibrated/{edNN}")
        elif isinstance(cal, str):
            network.load_state(cal)
        else:
            print("NO CALIBRATION VALUES USED.")
        self.Qref = np.abs(self.network[0].soma.Q()[0])
        self.Q0 = np.abs(self.network.Q()[0])
        if fix_ke:
            self.study_name += "_fix-ke" + "-ki"*fix_ki
            for neuron in self.neurons:
                neuron.soma.turn_off_ionic_effects(fix_ki=fix_ki)
                neuron.dendrite.turn_off_ionic_effects(fix_ki=fix_ki)
        if os.path.isfile(self.filename()):
            data = np.load(self.filename())
            self.t = data['t']
            self.V = data['V']
        else:
            self.t = np.array([t0])
            self.V = network._initial_conditions().reshape((-1, 1))
        self.set_network_to_solution_state()

    def __str__(self):
        return f"{type(self.network).__name__}"

    def _filename(self):
        filename = f"{type(self.network).__name__}_{self.study_name}"
        filename += f"_N={self.network.number_of_neurons}" 
        # solver info
        filename += f"_dt={self.dt:.0e}"
        if self.solver is not None:
            filename += f"_method={self.solver}"
        return filename

    def figpath(self):
        return f"figures/{self._filename()}"

    def filename(self):
        return f"results/{self._filename()}.npz"

    def delete(self):
        '''Delete solution data.'''
        os.remove(self.filename())

    def save(self):
        np.savez_compressed(self.filename(), t=self.t, V=self.V)

    def _update_network_state(self, V):
        self.network._update_resized_variables(V)
        self.compute_membrane_potentials()
        self.find_spikes()

    def get_index_from_time(self, t):
        return np.argmin(np.abs(self.t - t))

    def set_network_to_state(self, t):
        n = self.get_index_from_time(t)
        V = self.V[:, n].reshape((-1, 1))
        self._update_network_state(V)
        return V

    def set_network_to_current_state(self):
        V = self.V[:, -1].reshape((-1, 1))
        self._update_network_state(V)
        return V

    def set_network_to_solution_state(self):
        self._update_network_state(self.V)

    def shapshot(self, t, filename=None):
        self.set_network_to_state(t)
        if filename is None:
            n = self.get_index_from_time(t)
            filename = f"calibration/{self._filename()}_time={self.t[n]:.4f}s"
        self.network.save_state(filename, unique_neurons=True)
        self.set_network_to_solution_state()

    def solve(self, T, save, **args):
        '''Generic solver method'''
        if T - self.t[-1] < 1e-4:
            return
        self.set_network_to_current_state()
        t, V = self.network.simulate(
            t_f=T, 
            t_s=self.t[-1], 
            dt=self.dt,
            method=self.solver, 
            **args,
        )
        self.t = np.concatenate((self.t, t[1:]))
        self.V = np.concatenate((self.V, V[:, 1:]), axis=1)
        self.set_network_to_solution_state()
        if save:
            self.save()

    def run(self, T, save=True):
        '''Run simulation.'''
        self.solve(
            T=T, 
            save=save,
            skip=int(1e-4/self.dt),
            desc=f"Run ({T:3g} s)",
        )

    def distance_from_steady_state(self):
        V = self.set_network_to_current_state()
        dVdt = self.network.dVdt(self.t[-1], V)
        self.set_network_to_solution_state()
        return np.linalg.norm(dVdt)

    def find_spikes(self, Vth=-20):
        self.spike_indices = [find_peaks(Vm, Vth=Vth) for Vm in self.Vm]
        self.Ns = np.max([len(idx) for idx in self.spike_indices])
        self.spike_times = np.full((self.N, self.Ns), np.nan)
        for n, idx in enumerate(self.spike_indices):
            self.spike_times[n, :len(idx)] = self.t[idx]
        return self.spike_indices
    
    def firing_rates(self, t0=None, dt=None):
        if dt is not None:
            t0 = self.t[-1] - dt
        elif t0 is None:
            t0 = self.t[0]
        t0 = self.t[self.get_index_from_time(t0)]
        spikes = (self.spike_times >= t0).sum(axis=1)
        return spikes/(self.t[-1] - t0)

    def firing_rate_window(self, t, window):
        left = self.spike_times > (t - window/2)
        right = self.spike_times < (t + window/2)
        spikes = (left & right).sum(axis=1)
        return spikes/window

    def firing_rate_sliding_window(self, time_points, window):
        f = np.zeros((self.N, len(time_points)))
        for i, t in enumerate(time_points):
            f[:, i] = self.firing_rate_window(t, window)
        return f
    
    def interspike_intervals(self):
        return np.diff(self.spike_times, axis=1)

    def compute_membrane_potentials(self):
        '''membrane potential.'''
        self.Vm = np.array([neuron.soma.Vm for neuron in self.neurons])*1e3

    def dissynchrony(self, t):
        if 0 > t or t >= self.t[-1]:
            return np.nan
        # pad spike times
        spike_times = np.zeros((self.N, self.Ns + 2))
        spike_times[:, 1:-1] = self.spike_times
        spike_times[:, -1] = self.t[-1]
        spike_times[np.isnan(spike_times)] = self.t[-1]

        tP = np.full(self.N, 0, dtype=self.spike_times.dtype)
        tF = np.full(self.N, self.t[-1], dtype=self.spike_times.dtype)
        for n, spikes in enumerate(spike_times):
            prev = np.argwhere(spikes <= t)[-1][0]
            tP[n] = spikes[prev]
            tF[n] = spikes[prev + 1]
        ISI = tF - tP
        c = ISI/(ISI.mean()**2)
        xP = t - tP
        xF = tF - t
        S = 0
        for n in range(self.N):
            dtP = np.nanmin(np.abs(tP[n] - spike_times), axis=1)
            dtF = np.nanmin(np.abs(tF[n] - spike_times), axis=1)
            Sn = (dtP*xF[n] + dtF*xP[n])/ISI[n]
            S += (c*Sn).sum()
        return S/(self.N*(self.N - 1))
    
    def synchrony(self, ts, tf, N, pRNG):
        # Monte Carlo integration
        S = 0
        for _ in range(N):
            S += self.dissynchrony(t=pRNG.uniform(ts, tf))
        return 1 - S/N

    def santity_check(self):
        Q = np.abs(self.network.Q()[-1])
        print(f"Q is {Q:.0e} -- {Q/self.Qref:.0e} -- ({self.Q0:.0e}) -- {self._filename()}.")
        return Q/self.Qref

    def ion_se(self, X):
        idx = self.ion_map[X]
        return self.network.ECS.soma.ion[idx]
    
    def ion_de(self, X):
        idx = self.ion_map[X]
        return self.network.ECS.dendrite.ion[idx]
    
    def ion_si(self, X):
        idx = self.ion_map[X]
        ion = np.zeros((self.N, self.Nt))
        for n, neuron in enumerate(self.neurons):
            ion[n] = neuron.soma.ion[idx]
        return ion
    
    def ion_di(self, X):
        idx = self.ion_map[X]
        ion = np.zeros((self.N, self.Nt))
        for n, neuron in enumerate(self.neurons):
            ion[n] = neuron.dendrite.ion[idx]
        return ion
        
    @property
    def dT(self):
        return self.t[1] - self.t[0]

    @property
    def N(self):
        '''Number of neurons.'''
        return len(self.network)
    
    @property
    def Nt(self):
        '''Number of time points.'''
        return len(self.t)

    @property
    def ion_map(self):
        return self.network.ECS.soma.ion_map()

    @property
    def neurons(self):
        return self.network.neurons

    @classmethod
    def active_and_passive(cls, I, simplify, expansion=1, **args):
        '''One activa and one passive neuron.'''
        network = edpy.edHH() if simplify else edpy.edPR()
        # first (active)
        neuron1 = network.add_neuron(ECS_expansion=0.5*expansion)
        neuron1.soma.I_stim.strength = I*pA
        neuron1.soma.I_stim.t_on = 0
        # second (passive)
        neuron2 = network.add_neuron(ECS_expansion=0.5*expansion)
        # 
        study_name = f"active-passive_I={I:.4g}pA"
        if expansion != 1:
            study_name += f"_Vx={expansion:.1g}"
        return cls(network, study_name, **args)

    @classmethod
    def pulse(cls, I, t_on, simplify=True, V0=None, **args):
        '''One neuron with constant input, other one with pulse.'''
        network = edpy.edHH() if simplify else edpy.edPR()
        # neuron with constant input
        neuron1 = network.add_neuron()
        neuron1.soma.I_stim.strength = I*pA
        neuron1.soma.I_stim.t_on = 0
        study_name = f"pulse_I={I:.4g}pA_t-on="
        # neuron with pulse
        neuron2 = network.add_neuron()
        neuron2.soma.I_stim = edpy.stimulus.Stimulus.pulse(
            strength=(95 if simplify else 460)*pA, 
            t_on=round(t_on, 2), # limit decimals to centi
            duration=2e-3,
        )
        study_name += f"{t_on:.2f}s"
        self = cls(network, study_name, **args)
        if V0 is not None:
            self.V[:] = V0
            self.set_network_to_current_state()
        return self

    @classmethod
    def constant(cls, I, delay, simplify, N=2, expansion=1, **args):
        '''Network with N neurons with constant stimulus.'''
        network = edpy.edHH() if simplify else edpy.edPR()
        # add neurons
        for n in range(N):
            neuron = network.add_neuron(ECS_expansion=0.5*expansion)
            neuron.soma.I_stim.strength = I*pA
            neuron.soma.I_stim.t_on = delay*n
        study_name = f"constant_delay={delay:.2g}_I={I:.4g}pA"
        if expansion != 1:
            study_name += f"_Vx={expansion:.1g}"
        return cls(network, study_name, **args)

    @classmethod
    def noisy(cls, I, simplify, N=10, expansion=1, **args):
        '''Network with N neurons with noisy constant stimulus.'''
        pRNG = np.random.default_rng(42)
        network = edpy.edHH() if simplify else edpy.edPR()
        # add neurons
        for n in range(N):
            neuron = network.add_neuron(ECS_expansion=0.5*expansion)
            neuron.soma.I_stim = edpy.stimulus.Noisy(
                strength=I*pA, 
                sigma=0.25*I*pA,
                pRNG=pRNG,
                noise_interval=1e-4,
                t_on=0,
            )
        study_name = f"noisy_I={I:.4g}pA"
        if expansion != 1:
            study_name += f"_Vx={expansion:.1g}"
        return cls(network, study_name, **args)


if __name__ == "__main__":
    '''Setup for all studies in the paper.'''
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "study", 
        type=str,
        choices=("active-passive", "two", "pulse", "constant", "stability", "noisy"),
    )
    parser.add_argument(
        "-model", 
        type=str,
        default="edHH",
        choices=("edHH", "edPR"),
    )
    parser.add_argument(
        "-I", 
        type=float,
        default=np.nan,
    )
    parser.add_argument(
        "-I2", 
        type=float,
        default=np.nan,
    )
    parser.add_argument(
        "-time", 
        type=float,
        default=5,
    )
    parser.add_argument(
        "-level", 
        type=int,
        default=-1,
    )
    parser.add_argument(
        "-delay", 
        type=float,
        default=None,
    )
    parser.add_argument(
        "-Vx", 
        type=float,
        default=1,
    )
    parser.add_argument(
        "-dt", 
        type=float,
        default=2e-5,
    )
    parser.add_argument(
        "-N", 
        type=int,
        default=2,
    )
    parser.add_argument(
        "-fix_ke", 
        type=bool,
        default=False,
    )
    parser.add_argument(
        "-fix_ki", 
        type=bool,
        default=False,
    )
    args = parser.parse_args()

    if args.study == "noisy":
        '''Setup for Section 2.2'''
        args.time = 5
        sol = edSol.noisy(
            I=args.I, 
            simplify=(args.model == "edHH"),
            expansion=args.Vx,
            fix_ke=args.fix_ke,
            fix_ki=args.fix_ki,
        )
    elif args.study == "pulse":
        '''Setup for Section 2.3'''
        sol = edSol.active_and_passive(
            I=args.I,
            simplify=(args.model == "edHH"),
            expansion=args.Vx,
        )
    elif args.study == "constant": 
        '''Setup for Section 2.4'''
        sol = edSol.constant(
            I=args.I, 
            delay=args.delay, 
            simplify=(args.model == "edHH"),
            N=args.N, 
            expansion=args.Vx,
            fix_ke=args.fix_ke,
        )
    elif args.study == "stability":
        '''Setup for time step study (S11 Fig. and S12 Fig.)'''
        sol = edSol.constant(
            I={"edHH": 3.8, "edPR": 28}[args.model],
            delay=0.05,
            simplify=(args.model == "edHH"),
            N=2,
            dt=args.dt,
        )
    else:
        raise ValueError("Unknown study.")

    # RUN
    print(sol.filename())
    sol.run(T=(args.time*60))

    if args.study == "pulse" and args.level >= 0:
        t1, t2, t3 = sol.spike_times[0, -3:]
        n = sol.get_index_from_time(t1 + 0.5*(t1 - t2))
        t0 = sol.t[n]
        V0 = sol.V[:, n].reshape((-1, 1))
        N = 1 + (1 << args.level)
        print(f"\nISI: {t1} - {t2} s. {N = }.")
        for t_on in np.linspace(t1, t2, N):
            sol = edSol.pulse(
                I=args.I,
                t_on=t_on,
                simplify=(args.model == "edHH"),
                V0=V0,
                t0=t0,
            )
            print(sol.filename())
            sol.run(T=t3)