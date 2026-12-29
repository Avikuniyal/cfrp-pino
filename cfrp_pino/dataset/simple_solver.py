import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla

from cfrp_pino.dataset.make_shards import CALIBRATION as cfg

N = 64
W = 0.3048
D0 = 18.5
RHO_H = 2.19

def laplacian(n, dx):
    """Return the sparse [n*n, n*n] matrix that measures bending at every pixel"""
    T = sp.diags([1.0, -2.0, 1.0], [-1, 0, 1], shape=(n,n)) / dx**2
    I = sp.identity(n)
    return (sp.kron(I, T) + sp.kron(T, I)).tocsc()

def solve_reciprocal(s, eta, r, freqs, cfg=None):
    """Return g, complex64 [n_freq, N, N]: the response at every pixel"""
    
    n, dx = N-2, W / (N-1)
    L = laplacian(n, dx)
    D = D0 * s * (1 + 1j * eta)
    K = L @ sp.diags(D[1:-1, 1:-1].ravel()) @ L
    M = RHO_H * sp.diags(r[1:-1, 1:-1].ravel())
    push = np.zeros((N, N), dtype=complex)
    push[53, 20] = 1 / (dx**2)
    push = push[1:-1, 1:-1].ravel()
    g = np.zeros((len(freqs), N, N), dtype=np.complex64)
    for i, f in enumerate(freqs):
        omega = 2 * np.pi * f
        A = (K - omega**2 * M).tocsc()
        g[i, 1:-1, 1:-1] = sla.spsolve(A, push).reshape(n, n)
    return g

def local_stiffness_ratio(s_local, cfg=None):
    """Placeholder for kappa: just the local stiffness."""
    return s_local.astype(np.float32)

#test the code above
if __name__ == "__main__":
    n, dx = N - 2, W / (N - 1)
    L = laplacian(n, dx)
    print(L.shape, L.nnz)
    lam = np.sort(-sla.eigsh(L, k=4, sigma=0, return_eigenvectors=False))
    print(lam * np.sqrt(D0 / RHO_H) / (2 * np.pi))
    one = np.ones((N, N))
    g = solve_reciprocal(one, 0.02 * one, one, [60, 98.3, 170, 245.5])
    print(g.shape, g.dtype, np.abs(g).max(axis=(1, 2)))
    soft = one.copy()
    soft[28:36, 28:36] = 0.2
    g2 = solve_reciprocal(soft, 0.02 * one, one, [60, 98.3, 170, 245.5])
    print(np.abs(g2).max(axis=(1, 2)))