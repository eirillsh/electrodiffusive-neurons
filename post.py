import numpy as np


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


def is_sneaking(sol):
    return (sol.spike_times[1:] < sol.spike_times[:-1]).any()


def get_spike_minute(sol, minute=None):
    ts = sol.spike_times
    if minute is None:
        last_minute = (ts  > (sol.t[-1] - 60)).all(axis=0) 
    else:
        last_minute = (ts  > (minute*60 - 60)).all(axis=0) 
        last_minute &= (ts  <= minute*60).all(axis=0) 
    return last_minute


def phase(sol, minute=None):
    last_minute = get_spike_minute(sol, minute)
    theta = np.diff(sol.spike_times[:, last_minute], axis=0)
    return np.nanmean(theta, axis=1)


def phase_std(sol, minute=None):
    last_minute = get_spike_minute(sol, minute)
    theta = sol.spike_times[-1, last_minute] - sol.spike_times[0, last_minute]
    return np.nanstd(theta) 


def diff(a, b):
    return abs(a - b)


def islist(parameter):
    return isinstance(parameter, (list, tuple, np.ndarray))


def get_pulse_times(ref, level):
    N = 1 + (1 << level)
    deltas = np.linspace(*ref.spike_times[0, -3:-1], N)
    for n, delta in enumerate(deltas):
        deltas[n] = round(delta, 2)
    return deltas


def mean(values):
    if len(values.shape) > 1: 
        mean = np.zeros((2, values.shape[1]))
        mean[0] = np.nanmean(values, axis=0)
        mean[1] = np.nanstd(values, axis=0)
        return mean
    else:
        mean = np.nanmean(values)
        std = np.nanstd(values)
        return mean, std


def print_std(f_, std):
    '''mean with std - only works with decimals.'''
    if std > 0:
        n = -int(np.log10(std)) + 1
    else:
        n = 5
    return f"${{0:.{n}f}} \\pm {std:.1g}$".format(f_)


def print_mean(values):
    return print_std(*mean(values))


def exp_str(c):
    if 1 <= c <= 99:
        return f"{c:.0f}"
    r = int(np.floor(np.log10(c)))
    a = c/10**r
    if f"{a:.0f}" == "1":
        return f"10^{{{r}}}"
    return f"{a:.0f}\\cdot 10^{{{r}}}"


def show_cell_compartment_values(comp):
    E = comp.compute_reversal_potentials()
    ions = comp.ion_map()
    if isinstance(comp.Vm, float):
        print(f"\tVm = {comp.Vm*1e3:5.3f} mV.")
    else:
        print(f"\tVm = {comp.Vm[-1]*1e3:5.3f} mV.")
    for X in ions:
        print(f"\tE_{X:<2s} = {E[ions[X]][-1]*1e3:5.1f} mV.", end=" ")
        print(f"[{X:<2s}]i = {comp.ion[ions[X]][-1]:4.3g} M", end=" & ")
        print(f"[{X:<2s}]e = {comp.ECS.ion[ions[X]][-1]:4.3g} M", end=".\n")
    x_map = comp.gating_variable_map()
    for x in x_map:
        print(f"\t{x} = {comp.gating_variables[x_map[x], -1]:4.3g}")


def has_minima(ISI):
    first = 1 if np.isnan(ISI[0]) else 0
    print(f"First {ISI[first]:.4f}, min {np.nanmin(ISI):.4f}", np.any(ISI < ISI[first]))


def interspike_minimum(I, simplify, level=5):
    from main import edSol

    ref = edSol.active_and_passive(
        I=I,
        simplify=simplify,
    )
    ISI = ref.interspike_intervals()
    assert np.isnan(ISI[1]).all(), "Referance system: neuron #2 should not have APs!"
    f = ref.firing_rates(dt=60)[0]
    print(f"1/LISI {1/ISI[0, -1]:.3g} Hz.", end=" ")
    print(f" ({int(ref.t[-1]/60)} min: {f:.3g} Hz)")
    pulse_times = get_pulse_times(ref, level)
    t1, t2, t3 = ref.spike_times[0, -3:]
    N = len(pulse_times)
    burst_times = np.full(N, np.nan)
    ISI = np.full((N, 2), np.nan)
    for n, tb in enumerate(pulse_times):
        sol = edSol.pulse(
            I=I,
            t_on=tb,
            simplify=simplify,
        )
        if sol.neurons[1].soma.I_stim.t_on < t1:
            print(f'\x1b[1;30;41m{tb:.4f}\x1b[0m', end=" ")
            continue
        elif sol.neurons[1].soma.I_stim.t_on > t2:
            print(f'\x1b[1;30;41m{tb:.4f}\x1b[0m', end=" ")
            #continue
        else:
            print(f'{tb:.4f}', end=" ")
        # check that ts1 is same as ref
        burst_times[n] = sol.spike_times[1, 0]
        ISI[n] = sol.interspike_intervals()[0, 0:2]
    print()
    has_minima(ISI[:, 0])
    print(f"MIN: s2 = {burst_times[ISI[:, 0] == np.nanmin(ISI[:, 0])] - t1} s")
    return (t1, t2), burst_times, ISI,