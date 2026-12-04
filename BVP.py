import numpy as np
import scipy as sp
import scipy.sparse.linalg
import matplotlib.pyplot as plt

class BC(object):
    def __init__(self,value):
        self.value = value

class Dirichlet(BC):
    def __init__(self,value):
        BC.__init__(self,value)

class Neumann(BC):
    def __init__(self,value):
        BC.__init__(self,value)

def FDMd2dx2(L, BCleft, BCright, N=100):
    dx = L/(N+1)
    grid = np.linspace(0,L,N+2)[1:-1]
    main = [-2]*N
    sub = [1]*(N-1)
    sup = sub
    BCcorr = np.zeros(N)
    BCcorr[0] = BCleft.value / (dx**2)
    BCcorr[-1] = BCright.value / (dx**2)

    if isinstance(BCleft, Neumann) and isinstance(BCright, Neumann):
        raise NotImplementedError
    
    if isinstance(BCleft, Neumann):
        dx = L/(N+1/2)
        grid = np.linspace(0-dx/2,L,N+2)[1:-1]
        main[0] = -1
        BCcorr[0] = - BCleft.value / dx
        BCcorr[-1] = BCright.value / (dx**2)

    if isinstance(BCright, Neumann):
        dx = L/(N+1/2)
        grid = np.linspace(0,L+dx/2,N+2)[1:-1]
        main[-1] = -1
        BCcorr[0] = BCleft.value / (dx**2)
        BCcorr[-1] = BCright.value / dx

    A = 1/dx**2 * sp.sparse.diags([sub, main , sup], [-1, 0 , 1], format='csr')

    return dx, grid, A, BCcorr

def rebuildsolution(dx, grid,u, L, BCleft, BCright):
    grid_full = np.concatenate(([0], grid, [L]))
    u_full = np.concatenate(([BCleft.value], u, [BCright.value]))

    if isinstance(BCleft, Neumann):
        u_full[0] = u[0] - dx/2 * BCleft.value
       
    if isinstance(BCright, Neumann):
        u_full[-1] = u[-1] + dx/2 * BCright.value

    return grid_full, u_full

def FDMSturmLiouville(L, BCleft, BCright, q, p=1, N=100):
    dx, grid, A, BCcorr = FDMd2dx2(L, BCleft, BCright, N)
    qs = scipy.sparse.diags(q(grid), 0, format = 'csr')
    T = A - qs
    return grid, T

