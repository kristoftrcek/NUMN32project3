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
    a = -1
    T = 2
    g = lambda x: np.exp(-100 * (x-0.5)**2) + np.sin(2 * np.pi * x)
    Nx = 150
    Nt = 1000
    solver = LaxWendroff(a, T, g, Nx, Nt)
    _, uu = solver.integrate()
    uu = np.concatenate((uu, uu[0,:].reshape(1, -1)), axis=0)  # wrap around for periodic BCs
    TT, XX = np.meshgrid(solver.t_grid, np.concatenate((solver.x_grid, [1])))

    fig = plt.figure()
    ax = fig.add_subplot(projection='3d')
    ax.plot_surface(TT, XX, uu, cmap='jet')
    ax.view_init(90, 180, 0)
    plt.show()