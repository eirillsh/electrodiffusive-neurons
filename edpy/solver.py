import time
import numpy as np
import tqdm


def time_elapsed(start_time):
    elapsed = (time.time() - start_time)
    if elapsed < 60:
        units = "seconds"
    elif elapsed < 3600:
        elapsed /= 60
        units = "minutes"
    else:
        elapsed /= 3600
        units = "hours"
    return f"Timed at {elapsed:.1f} {units}."


def RK4(V0, dVdt, t_s, t_f, dt, M, tol=1e-9, trange=tqdm.trange, **args):
    '''Use own solver, without adaptive time steps.'''
    if M < 1:
        raise ValueError("M in RK4 must be at least one.")
    dT = M*dt
    Nt = int((t_f - t_s)/dT)
    t = np.linspace(0, Nt, Nt+1)*dT + t_s
    V = np.empty((V0.size, Nt+1))
    V[:, 0] = Vn = V0
    tn = t_s
    assert Nt == (len(t) - 1)
    assert abs(t[1] - t[0] - dT) < tol
    
    h2, h3, h4 = dt/3, 2/3*dt, dt
    a21 = dt/3
    a31, a32 = -dt/3, dt
    a41, a42, a43 = dt, -dt, dt
    b1, b2, b3, b4 = dt/8, 3/8*dt, 3/8*dt, dt/8
    if M == 1:
        for n in trange(Nt, **args):
            k1 = dVdt(tn, Vn)
            k2 = dVdt(tn + h2, Vn + a21*k1)
            k3 = dVdt(tn + h3, Vn + a31*k1 + a32*k2)
            k4 = dVdt(tn + h4, Vn + a41*k1 + a42*k2 + a43*k3)
            Vn += b1*k1 + b2*k2 + b3*k3 + b4*k4
            tn += dt
            V[:, n+1] = Vn
    else:
        for n in trange(Nt, **args):
            for m in range(M):
                k1 = dVdt(tn, Vn)
                k2 = dVdt(tn + h2, Vn + a21*k1)
                k3 = dVdt(tn + h3, Vn + a31*k1 + a32*k2)
                k4 = dVdt(tn + h4, Vn + a41*k1 + a42*k2 + a43*k3)
                Vn += b1*k1 + b2*k2 + b3*k3 + b4*k4
                tn += dt
            V[:, n+1] = Vn
    assert abs(tn - t[-1]) < 0.1*dt, f"{abs(tn - t[-1]) = :.1e}!"
    return t, V