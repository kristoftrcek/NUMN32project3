import numpy as np
import scipy as sp
import scipy.linalg
from matplotlib import pyplot as plt

from IVP import *


class Advection(IVP):
    def __init__(self, t0, T, y0, a):
        super().__init__(t0, T, y0)
        self.a = a

    def f(self, t, y):
        raise NotImplementedError("Advection equation is not implemented in f(t,y)")


class LaxWendroff(Solver):
    def __init__(self, a, T, g, Nx, Nt):
        self.Nx = Nx
        self.Nt = Nt
        self.dx = 1/Nx
        self.dt = T/Nt
        self.mu = self.dt/self.dx
        self.a_mu = a * self.mu  # precompute to save time
        self.x_grid = np.linspace(0, 1, Nx, endpoint=False)
        self.t_grid = np.linspace(0, T, Nt+1)
        self.y0 = g(self.x_grid)
        ivp = Advection(0, T, self.y0, a)
        super().__init__(ivp, Nt)

    def step(self, tn, un):
        uj_minus = np.roll(un, 1)
        uj_plus = np.roll(un, -1)
        return self.a_mu/2 * (1+self.a_mu) * uj_minus + (1 - self.a_mu**2) * un - self.a_mu/2 * (1 - self.a_mu) * uj_plus



if __name__ == "__main__":
    a = 1
    T = 5
    g = lambda x: np.exp(-100 * (x-0.5)**2)# + np.sin(2 * np.pi * x)
    N_x = 150
    N_t = 800
    del_x = 1/(N_x)
    del_t = T/N_t
    cfl = del_t/del_x
    
    solver = LaxWendroff(a, T, g, N_x, N_t)
    _, uu = solver.integrate()
    uu = np.concatenate((uu, uu[0,:].reshape(1, -1)), axis=0)  # wrap around for periodic BCs
    TT, XX = np.meshgrid(solver.t_grid, np.concatenate((solver.x_grid, [1])))

    fig = plt.figure()
    ax1 = fig.add_subplot(1,2,1, projection='3d')
    ax1.plot_surface(TT, XX, uu, cmap='jet')
    ax1.set_title(f"Lax-Wendroff, C={cfl:.3f}")
    ax1.set_xlabel('$t$'); ax1.set_ylabel('$x$'); ax1.set_zlabel('$u$')
    ax1.view_init(90, 180, 0)

    N_t = 741
    del_t = T/N_t
    cfl = del_t/del_x
    solver = LaxWendroff(a, T, g, N_x, N_t)
    _, uu = solver.integrate()
    uu = np.concatenate((uu, uu[0,:].reshape(1, -1)), axis=0)  # wrap around for periodic BCs
    TT, XX = np.meshgrid(solver.t_grid, np.concatenate((solver.x_grid, [1])))

    ax2 = fig.add_subplot(1,2,2, projection='3d')
    ax2.plot_surface(TT, XX, uu, cmap='jet')
    ax2.set_title(f"Lax-Wendroff, C={cfl:.3f}")
    ax2.set_xlabel('$t$'); ax2.set_ylabel('$x$'); ax2.set_zlabel('$u$')
    ax2.view_init(90, 180, 0)

    plt.show()


    # conservation of the RMS norm over time
    N_x = 100
    N_t = 500
    del_x = 1/(N_x)
    del_t = T/N_t
    cfl1 = del_t/del_x
    
    solver = LaxWendroff(a, T, g, N_x, N_t)
    _, uu = solver.integrate()
    rms_norms1 = np.linalg.norm(uu, axis=0) / np.sqrt(np.shape(uu)[0])  # compute RMS norm at each time step

    N_x = 90
    N_t = 500
    del_x = 1/(N_x)
    del_t = T/N_t
    cfl2 = del_t/del_x
    
    solver = LaxWendroff(a, T, g, N_x, N_t)
    _, uu = solver.integrate()
    rms_norms2 = np.linalg.norm(uu, axis=0) / np.sqrt(np.shape(uu)[0])  # compute RMS norm at each time step

    N_x = 101
    N_t = 500
    del_x = 1/(N_x)
    del_t = T/N_t
    cfl3 = del_t/del_x
    
    solver = LaxWendroff(a, T, g, N_x, N_t)
    _, uu = solver.integrate()
    rms_norms3 = np.linalg.norm(uu, axis=0) / np.sqrt(np.shape(uu)[0])  # compute RMS norm at each time step

    plt.plot(solver.t_grid, rms_norms1, label=f'$a \Delta t /\Delta x={cfl1:.3f}$')
    plt.plot(solver.t_grid, rms_norms2, label=f'$a \Delta t /\Delta x={cfl2:.3f}$')
    plt.plot(solver.t_grid, rms_norms3, label=f'$a \Delta t /\Delta x={cfl3:.3f}$')
    plt.title(f"RMS norm over time, $a={a}$")
    plt.xlabel('$t$'); plt.ylabel('RMS norm')
    plt.grid()
    plt.legend()
    plt.show()

