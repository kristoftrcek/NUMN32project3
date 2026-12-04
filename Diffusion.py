import numpy as np
import scipy as sp
import scipy.linalg
from matplotlib import pyplot as plt

from BVP import *
from IVP import *


class TimePartDiff(IVP):
    def __init__(self, t0, T, y0, A, BCcorr):
        super().__init__(t0, T, y0)
        self.A = A
        self.BCcorr = BCcorr

    def f(self, t, y):
        return self.A @ y + self.BCcorr


class DiffusionSolver:
    def __init__(self, T, g, N_x, N_t, BCleft, BCright, timesolver):
        """
        Assume we are solving 1d diffusion on (0,1) from t=0
        """
        self.N_x = N_x
        self.N_t = N_t
        self.dx, self.x_grid, A, BCcorr = FDMd2dx2(1, BCleft, BCright, N_x)
        self.BCleft = BCleft
        self.BCright = BCright

        y0 = g(self.x_grid)
        IC = TimePartDiff(0, T, y0, A, BCcorr)
        self.solver = timesolver(IC, N_t)

    def integrate(self):
        self.solver.integrate()
        self.grid = self.solver.grid
        self.us = self.solver.us
        return self.grid, self.us


def FDMddx(L, BCleft, BCright, N=100):
    dx = L/(N+1)
    grid = np.linspace(0,L,N+2)[1:-1]
    sub = [1] * (N-1)
    main = [0] * N
    sup = [-1] * (N-1)
    BCcorr = np.zeros(N)
    BCcorr[0] = -BCleft.value / (2*dx)
    BCcorr[-1] = BCright.value / (2*dx)

    if isinstance(BCleft, Neumann) and isinstance(BCright, Neumann):
        raise NotImplementedError
    
    if isinstance(BCleft, Neumann):
        dx = L/(N+1/2)
        grid = np.linspace(0-dx/2,L,N+2)[1:-1]
        main[0] = -1
        BCcorr[0] = BCleft.value / 2 

    if isinstance(BCright, Neumann):
        dx = L/(N+1/2)
        grid = np.linspace(0,L+dx/2,N+2)[1:-1]
        main[-1] = 1
        BCcorr[-1] = BCright.value / 2

    A = 1/(2*dx) * sp.sparse.diags([sub, main, sup], [-1, 0, 1], format='csr')

    return dx, grid, A, BCcorr


def solOnMesh(solver):
    """
    solver.integrate() must be called before this function, otherwise solver.grid and solver.us will not exist
    """
    tt = solver.grid
    xx = np.concatenate(([0], solver.x_grid, [1]))
    TT, XX = np.meshgrid(tt, xx)
    uu = np.zeros_like(TT)
    for i, u in enumerate(solver.us.T):
        _, uu[:,i] = rebuildsolution(solver.dx, solver.x_grid, u, 1, solver.BCleft, solver.BCright)
    return TT, XX, uu


if __name__ == "__main__":
    def g(x):
        return np.sin(np.pi*x)

    diffProblem = DiffusionSolver(1, g, 50, 5180, Dirichlet(0), Dirichlet(0), ExplicitEuler)
    diffProblem.integrate()
    TT, XX, uu = solOnMesh(diffProblem)
    fig = plt.figure()
    ax = fig.add_subplot(projection='3d')
    ax.plot_surface(TT, XX , uu, cmap='jet')
    ax.view_init(90, 180, 0)
    plt.show()

    def g(x):
        return np.sin(4.5*np.pi*x) + x
    
    diffProblem = DiffusionSolver(0.04, g, 100, 100, Dirichlet(0), Neumann(1), TrapezoidalRule)
    diffProblem.integrate()
    TT, XX, uu = solOnMesh(diffProblem)
    fig = plt.figure()
    ax = fig.add_subplot(projection='3d')
    ax.plot_surface(TT, XX , uu, cmap='jet')
    ax.view_init(90, 180, 0)
    plt.show()




