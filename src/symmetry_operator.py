"""
Symmetry Operator Module for Structural FEA (Euler-Bernoulli Mechanics).
Constructs the discrete mixed-parity spatial reflection operator T_mech and computes
its exact spectral basis for quantum circuit subspace confinement.
"""
import numpy as np

def build_parity_operator(n_elem):
    """
    Construct discrete mechanics-specific spatial reflection operator T_mech
    for a simply supported Euler-Bernoulli beam with n_elem elements.
    
    Active DOFs (total = 2*n_elem):
      Node 0: theta_0 (index 0)
      Node j (1 <= j < n_elem): u_j (index 2j-1), theta_j (index 2j)
      Node n_elem: theta_n (index 2*n_elem - 1)
      
    Parity rules under reflection x -> L - x:
      u_j -> +u_{n_elem - j}     (EVEN Parity: +1)
      theta_j -> -theta_{n_elem - j} (ODD Parity: -1)
    """
    n_dofs = 2 * n_elem
    T = np.zeros((n_dofs, n_dofs), dtype=float)
    
    # Boundary slopes: theta_0 <-> -theta_n
    T[2 * n_elem - 1, 0] = -1.0
    T[0, 2 * n_elem - 1] = -1.0
    
    # Interior nodes
    for j in range(1, n_elem):
        j_refl = n_elem - j
        # Transverse displacement: EVEN (+1)
        T[2 * j_refl - 1, 2 * j - 1] = +1.0
        # Rotational slope: ODD (-1)
        T[2 * j_refl, 2 * j] = -1.0
        
    return T

def compute_parity_eigenbasis(T):
    """
    Compute orthogonal transformation V such that:
      V^T T V = diag(+1, ..., +1, -1, ..., -1)
    where the first half of the columns correspond to eigenvalue +1,
    and the second half correspond to eigenvalue -1.
    """
    n = T.shape[0]
    eigvals, V = np.linalg.eigh(T)
    # Sort eigenvalues descending so +1 comes first
    idx = np.argsort(-eigvals)
    eigvals_sorted = eigvals[idx]
    V_sorted = V[:, idx]
    
    half = n // 2
    assert np.allclose(eigvals_sorted[:half], 1.0, atol=1e-10), "First half eigenvalues must be +1"
    assert np.allclose(eigvals_sorted[half:], -1.0, atol=1e-10), "Second half eigenvalues must be -1"
    
    return V_sorted, eigvals_sorted
