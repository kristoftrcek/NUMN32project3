import numpy as np
import scipy as sp
import scipy.linalg
from matplotlib import pyplot as plt
from IVP import *

class Burgers(IVP):
    def __init__(self, t0, T, y0, d):
        super().__init__(t0,T,y0)
        self.d = d

    def f(self,t,y):
        raise NotImplementedError

def periodic_d2dx2(N,dx):
    main = -2 *np.ones(N)
    off = np.ones(N-1)
    T = sp.sparse.diags([off, main, off], [-1,0,1], format = 'lil')

    T[0,N-1] = 1
    T[N-1,0] = 1

    return T.tocsc() / dx**2

class ViscousBurgersSolver(Solver):
    def __init__(self,d,T,g,Nx,Nt):
        self.d = d
        self.Nx = Nx
        self.dx = 1 / Nx
        self.dt = T / Nt
        self.x_grid = np.linspace(0, 1, Nx, endpoint=False)
        self.t_grid = np.linspace(0, T, Nt+1)
        y0 = g(self.x_grid)
        super().__init__(Burgers(0,T,y0,d), Nt)

        self.Tdx = periodic_d2dx2(Nx, self.dx)
        I = sp.sparse.identity(Nx, format='csc')
        self.B = I + d * self.dt / 2 * self.Tdx #rhs matrix
        self.lu = sp.sparse.linalg.splu(I - d * self.dt / 2 * self.Tdx) #lhs factorised

    def LW(self, U):
        Uminus = np.roll(U,1)
        Uplus = np.roll(U,-1)

        ux = (Uplus - Uminus) / (2*self.dx)
        uxx = (Uminus - 2*U + Uplus) / (self.dx**2)

        return U - self.dt*U*ux +(self.dt**2)/2 * (2*U * ux**2 + U**2 * uxx)

    def step(self,tn,un):
        V = self.LW(un)
        return self.lu.solve(self.B @ V)

def periodic_solution(solver):
    """Append the periodic copy u(t,1) = u(t,0) for plotting."""
    uu = np.vstack((solver.us, solver.us[0, :]))
    xx = np.append(solver.x_grid, 1)
    return xx, uu

def plot_surface(solver):
    xx, uu = periodic_solution(solver)
    TT, XX = np.meshgrid(solver.t_grid, xx)
    fig = plt.figure()
    ax = fig.add_subplot(projection='3d')
    ax.plot_surface(TT, XX, uu, cmap='viridis')
    ax.set_xlabel('$t$'); ax.set_ylabel('$x$'); ax.set_zlabel('$u$')
    ax.set_title(f"Viscous Burgers', $d={d}$, $N={Nx}$, $M={Nt}$")
    ax.view_init(90, 180, 0)


def plot_snapshots(solver, times, title, ax=None):
    """Plot u(t, x) against x for each t in times. Draws into ax if given, else a new figure."""
    if ax is None:
        _, ax = plt.subplots()
    xx, uu = periodic_solution(solver)
    for t in times:
        i = int(round(t / solver.dt))          # index of the time step closest to t
        ax.plot(xx, uu[:, i], label=f"$t={solver.t_grid[i]:.2f}$")
    ax.set_xlabel('$x$'); ax.set_ylabel('$u$')
    ax.set_title(title)
    ax.legend()


if __name__ == "__main__":
    d = 0.01
    T = 1
    g = lambda x: 1.5 * np.exp(-40 * (x - 0.4)**2)
    Nx = 250
    Nt = 1000
    times = [0, 0.15, 0.3, 0.45, 0.6]

    solver = ViscousBurgersSolver(d, T, g, Nx, Nt)
    solver.integrate()
    solver0 = ViscousBurgersSolver(0, T, g, Nx, Nt)
    solver0.integrate()


    plot_snapshots(solver, times, f"Viscous Burgers', $d={d}$, $N={Nx}$, $M={Nt}$")
    plot_surface(solver)


    fig, axs = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    plot_snapshots(solver, times, f"$d={d}$", axs[0])
    plot_snapshots(solver0, times, "$d=0$", axs[1])
    fig.suptitle(f"Viscous Burgers' with and without diffusion, $N={Nx}$, $M={Nt}$")
    fig.tight_layout()


    plt.show()