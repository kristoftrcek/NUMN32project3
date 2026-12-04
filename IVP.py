import numpy as np
import scipy as sp
import scipy.linalg
import matplotlib.pyplot as plt


from abc import ABC, abstractmethod

globaltol = 1e-6

class IVP(ABC):
    def __init__(self, t0, T, y0):
        self.t0 = t0 
        self.T = T
        self.y0 = y0

    @abstractmethod
    def f(self, t, y) -> np.ndarray:
        pass

class LTE(IVP):
    def __init__(self, t0, T, y0, A):
        super().__init__(t0, T, y0)
        if isinstance(A, int):
            A = np.array([[A]])
        self.A = A

    def f(self, t, y):
        return self.A @ y

    def exact(self,t):
        return scipy.linalg.expm( (t - self.t0) * self.A) @ self.y0

    def exact_grid(self,ts):
        exactsol = np.zeros( (len(self.y0), len(ts)) )
        for i, t in enumerate(ts):
            exactsol[:,i] = self.exact(t)
        return exactsol
    
class Solver(ABC):
    errest:float
    errestold:float
    k:float
    h:float

    def __init__(self, ivp, N, tol = globaltol, adaptive = False):
        self.ivp = ivp
        self.N = N
        self.u = ivp.y0
        self.grid = np.linspace(ivp.t0, ivp.T, N+1) if adaptive==False else [ivp.t0]
        self.h = (ivp.T - ivp.t0) / N if adaptive==False else np.nan
        self.tol = tol
        self.adaptive = adaptive
        
    @abstractmethod
    def step(self, tn, un) -> np.ndarray:
        pass

    def integrate(self):
        self.u = self.ivp.y0

        if self.adaptive == False:
            self.us = np.zeros((len(self.ivp.y0), self.N+1))
            self.us[:,0] = self.u
            for i in range(self.N):
                self.u = self.step(self.grid[i],self.u)
                self.us[:,i+1] = self.u
            return self.grid, self.us

        else:
            t0 = self.ivp.t0
            T = self.ivp.T
            self.errest = self.tol
            self.h = (np.abs(T-t0)*self.tol**(1/self.k))/(100*(1+scipy.linalg.norm(self.ivp.f(t0,self.ivp.y0))))
            self.grid = [t0]
            us = [self.u]
            t=t0

            while t < T:
                last = t + self.h >= T
                if last: self.h = T-t #restricts to not go past T

                self.u = self.step(t,self.u)
                t = T if last else t + self.h

                self.grid.append(t)
                us.append(self.u)

                self.h = self.newstep()

            self.grid = np.array(self.grid)
            self.us = np.array(us).T # dim x number of points
            self.N = len(self.grid) - 1 
            return self.grid, self.us

    def newstep(self):
        return (self.tol / self.errest) ** (2 / (3*self.k)) * (self.tol / self.errestold)**(-1/(3*self.k))*self.h


class ExplicitEuler(Solver):
    def __init__(self, ivp, N):
        super().__init__(ivp, N)
        
    def step(self, tn, un):
        return un + self.h * self.ivp.f(tn,un)


class ImplicitEuler(Solver):
    def __init__(self, ivp, N):
        super().__init__(ivp, N)

    def step(self, tn, un):
        if isinstance(self.ivp, LTE):
            return np.linalg.solve(np.eye(len(un)) - self.h * self.ivp.A, un)
        
        def f(u_next):
            """Function that has u_{n+1} as a root."""
            return u_next - un - self.h * self.ivp.f(tn + self.h, u_next)
        sol = scipy.optimize.root(f, un, method="hybr", tol=1e-12)
        return sol.x


class TrapezoidalRule(Solver):
    def __init__(self, ivp, N):
        super().__init__(ivp, N)

    def step(self, tn, un):
        if isinstance(self.ivp, LTE):
            rhs = un + self.h/2 * self.ivp.A @ un
            mat = np.eye(len(un)) - self.h/2 * self.ivp.A
            return np.linalg.solve(mat, rhs)
        
        def f(u_next):
            """Function that has u_{n+1} as a root."""
            return u_next - un - self.h/2 * (self.ivp.f(tn, un) + self.ivp.f(tn + self.h, u_next))
        sol = scipy.optimize.root(f, un, method="hybr", tol=1e-12)
        return sol.x


class RK4(Solver):
    def __init__(self, ivp, N):
        super().__init__(ivp, N)

    def step(self,tn, un):
        Y1d = self.ivp.f(tn,un)
        Y2d = self.ivp.f(tn + self.h/2, un + self.h * Y1d / 2)
        Y3d = self.ivp.f(tn + self.h/2, un + self.h * Y2d / 2)
        Y4d = self.ivp.f(tn + self.h, un + self.h * Y3d)

        return un + self.h/6 * (Y1d + 2*Y2d + 2*Y3d + Y4d)


class RK34(Solver):
    def __init__(self, ivp, N=None, tol=globaltol, adaptive=True):
        super().__init__(ivp, N, tol, adaptive)
        self.k = 4
        self.errest = tol
        
    def step(self,tn, un):
        self.errestold = self.errest 

        Y1d = self.ivp.f(tn,un)
        Y2d = self.ivp.f(tn + self.h/2, un + self.h * Y1d / 2)
        Y3d = self.ivp.f(tn + self.h/2, un + self.h * Y2d / 2)
        Z3d = self.ivp.f(tn + self.h, un - self.h * Y1d + 2 * self.h * Y2d)
        Y4d = self.ivp.f(tn + self.h, un + self.h * Y3d)

        self.errest = scipy.linalg.norm(self.h/6  * (2 * Y2d + Z3d - 2 * Y3d - Y4d))

        return un + self.h/6 * (Y1d + 2*Y2d + 2*Y3d + Y4d)   


class BDF(Solver):
    def __init__(self, ivp, N, replacement_solver=RK4):
        """BDF3 implementation"""
        super().__init__(ivp, N)
        self.replacement_solver = replacement_solver(ivp, N)
        self.curr_step = 0
        self.prev_steps = np.zeros((4, len(ivp.y0)))

    def step(self, tn, un):
        self.prev_steps[self.curr_step%4] = un
        self.curr_step += 1
        if self.curr_step < 4:
            return self.replacement_solver.step(tn, un)
        else:
            if isinstance(self.ivp, LTE):
                M = np.eye(len(un)) - 6/11 * self.h * self.ivp.A
                rhs = 18/11 * self.prev_steps[(self.curr_step-1)%4] - 9/11 * self.prev_steps[(self.curr_step-2)%4] + 2/11 * self.prev_steps[(self.curr_step-3)%4]
                return np.linalg.solve(M, rhs)
            
            def f(u_next):
                """Function that has u_{n+3} as a root."""
                return u_next - 18/11 * self.prev_steps[(self.curr_step-1)%4] + 9/11 * self.prev_steps[(self.curr_step-2)%4] - 2/11 * self.prev_steps[(self.curr_step-3)%4] - 6/11 * self.h * self.ivp.f(tn + self.h, u_next)
            sol = scipy.optimize.root(f, un, method="hybr", tol=1e-12)
            return sol.x


class Evaluator:
    def __init__(self, ivp, solver_type, adaptive=False, tol=globaltol):
        self.ivp = ivp
        self.solver_type = solver_type
        self.adaptive = (solver_type==RK34)
        self.tol = tol

    def make_solver(self, N=None, tol=None):
        if not self.adaptive:
            return self.solver_type(self.ivp, N)
        return self.solver_type(self.ivp, None, tol=self.tol if tol is None else tol, adaptive=True)

    def errvstime(self, N=None, relative=False):
        solver = self.make_solver(N)
        solver.integrate()

        exact = self.ivp.exact_grid(solver.grid)
        errs = scipy.linalg.norm(solver.us - exact, axis=0)  # one norm per grid point
        if relative:
            errs /= scipy.linalg.norm(exact, axis=0)
        return solver.grid, errs

    def errvsh(self, Ns, relative=False):
        if self.adaptive:
            raise ValueError()

        errs = np.zeros(len(Ns))
        hs = np.zeros(len(Ns))
        last_exact = self.ivp.exact(self.ivp.T)

        for i, N in enumerate(Ns):
            solver = self.make_solver(N)
            solver.integrate()
            errs[i] = scipy.linalg.norm(solver.us[:, -1] - last_exact)
            if relative:
                errs[i] /= scipy.linalg.norm(last_exact)
            hs[i] = solver.h

        return hs, errs