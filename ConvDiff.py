import numpy as np
import scipy as sp
import scipy.linalg
from matplotlib import pyplot as plt

from BVP import *
from Diffusion import *
from IVP import *


class TimePartConv(IVP):
    def __init__(self, t0, T, y0, Tdelx, Sdelx, a, d, BCcorr):
        super().__init__(t0, T, y0)
        self.Tdelx = Tdelx
        self.Sdelx = Sdelx
        self.a = a
        self.d = d
        self.BCcorr = BCcorr # bndCond from diffusion and convection
        self.mat = Tdelx * d - Sdelx * a # convection-diffusion matrix

    def f(self, t, y):
        return self.mat @ y + self.BCcorr

    # def exact(self, t):
    #     v = scipy.sparse.linalg.spsolve(self.mat, self.BCcorr)
    #     return scipy.sparse.linalg.expm((t - self.t0) * self.mat) @ (self.y0 + v) - v

    # def exact_grid(self, ts):
    #     exactsol = np.zeros( (len(self.y0), len(ts)) )
    #     for i, t in enumerate(ts):
    #         exactsol[:,i] = self.exact(t)
    #     return exactsol


class ConvDiffSolver:
    def __init__(self, a, d, T, g, N_x, N_t, BCleft, BCright, timesolver):
        """
        Assume we are solving 1d convection-diffusion on (0,1) from t=0
        """
        self.N_x = N_x
        self.N_t = N_t
        self.dx, self.x_grid, Tdelx, BCcorr1 = FDMd2dx2(1, BCleft, BCright, N_x)
        _, _, Sdelx, BCcorr2 = FDMddx(1, BCleft, BCright, N_x)
        self.BCleft = BCleft
        self.BCright = BCright

        y0 = g(self.x_grid)
        IC = TimePartConv(0, T, y0, Tdelx, Sdelx, a, d, d*BCcorr1 - a*BCcorr2)
        self.solver = timesolver(IC, N_t)

    def integrate(self):
        self.solver.integrate()
        self.grid = self.solver.grid
        self.us = self.solver.us
        return self.grid, self.us


if __name__ == "__main__":

    a = 1
    d = 0.1
    T = 0.5
    g = lambda x: np.exp(-100 * (x-0.5)**2)
    g = lambda x: np.where(x == 0, 1, np.sin(np.pi * 5 * x) / (np.pi * 5 * x)) + x**2/2
    N_x = 100
    N_t = int(100 * T)
    BCleft = Dirichlet(g(0))
    BCright = Dirichlet(g(1))
    solver = ConvDiffSolver(a, d, T, g, N_x, N_t, BCleft, BCright, timesolver=TrapezoidalRule)
    solver.integrate()
    TT, XX, uu = solOnMesh(solver)

    fig = plt.figure()
    ax1 = fig.add_subplot(1, 2, 1, projection='3d')
    ax1.set_title(f"Dirichlet condition at x=1")#: a={a}, d={d}, Pe={np.abs(a/d):.2f}")
    ax1.plot_surface(TT, XX , uu, cmap='jet')
    ax1.set_xlabel('$t$'); ax1.set_ylabel('$x$'); ax1.set_zlabel('$u$')
    ax1.view_init(90, 180, 0)
    
    BCright = Neumann(0)

    solver =ConvDiffSolver(a, d, T, g, N_x, N_t, BCleft, BCright, timesolver=TrapezoidalRule)
    solver.integrate()
    TT, XX, uu = solOnMesh(solver)

    ax2 = fig.add_subplot(1, 2, 2, projection='3d')
    ax2.set_title(f"Neumann condition at x=1")#: a={a}, d={d}, Pe={np.abs(a/d):.2f}")
    ax2.plot_surface(TT, XX, uu, cmap='jet')
    ax2.set_xlabel('$t$'); ax2.set_ylabel('$x$'); ax2.set_zlabel('$u$')
    ax2.view_init(90, 180, 0)

    plt.show()

    print(f"a={a}, d={d}, Pe={np.abs(a/d):.2f}")

    # # Calculate the exact solution on the mesh and plot the difference
    # solver.us = solver.solver.ivp.exact_grid(solver.grid)
    # TT, XX, uu1 = solOnMesh(solver)
    # fig = plt.figure()
    # ax = fig.add_subplot(projection='3d')
    # ax.set_title("Error of the solution")
    # ax.plot_surface(TT, XX , uu1-uu, cmap='jet')
    # ax.view_init(90, 180, 0)
    # plt.show()
