"""
Classical FEA residual, mass-orthogonality, and Pauli reconstruction checks.
"""
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np
import scipy.linalg as la
from qiskit.quantum_info import SparsePauliOp

from src.fea import assemble_beam, apply_simply_supported_bc, classical_modal_analysis, analytical_simply_supported
from src.truss import assemble_truss, apply_fixed_fixed_bc, classical_modal_analysis as truss_classical_modal, analytical_fixed_fixed
from src.generalized_vqe import build_generalized_operators

def audit_beam_mathematics():
    print(" BEAM FEA RESIDUALS & ORTHOGONALITY")
    
    E, I, rho, A, L = 200e9, 8.33e-6, 7850.0, 0.01, 1.0
    
    for n_elem in [2, 4, 8, 16]:
        K, M = assemble_beam(n_elem, E, I, rho, A, L)
        K_red, M_red, _ = apply_simply_supported_bc(K, M, n_elem)
        w, modes = classical_modal_analysis(K_red, M_red)
        
        # 1. Symmetry check
        sym_K = np.linalg.norm(K_red - K_red.T) / np.linalg.norm(K_red)
        sym_M = np.linalg.norm(M_red - M_red.T) / np.linalg.norm(M_red)
        
        # 2. Positive definiteness
        min_eig_K = np.min(np.linalg.eigvalsh(K_red))
        min_eig_M = np.min(np.linalg.eigvalsh(M_red))
        
        # 3. Modal residuals
        max_res = 0.0
        for i in range(len(w)):
            lam = w[i] ** 2
            phi = modes[:, i]
            num = np.linalg.norm(K_red @ phi - lam * M_red @ phi)
            den = np.linalg.norm(K_red @ phi) + abs(lam) * np.linalg.norm(M_red @ phi)
            res = num / max(den, 1e-15)
            if res > max_res:
                max_res = res
                
        # 4. Mass orthogonality: Phi^T M Phi == I
        mass_ortho = np.linalg.norm(modes.T @ M_red @ modes - np.eye(len(w)))
        
        eps = np.finfo(float).eps
        cond_K = np.linalg.cond(K_red)
        lapack_bound = cond_K * eps
        print(f"[{n_elem:2d} Elements | {2*n_elem:2d} DOFs] cond(K): {cond_K:.1e} | LAPACK bound: {lapack_bound:.1e} | Max Residual: {max_res:.2e} | Mass Ortho Error: {mass_ortho:.2e}")
        assert sym_K < 1e-14, "K_red is not symmetric!"
        assert sym_M < 1e-14, "M_red is not symmetric!"
        assert min_eig_K > 0, "K_red is not positive definite!"
        assert min_eig_M > 0, "M_red is not positive definite!"
        # Scale-dependent tolerance: must not exceed 5x the theoretical LAPACK backward error bound
        assert max_res < 5.0 * lapack_bound, f"Modal residual exceeds LAPACK theoretical bound: {max_res} vs {lapack_bound}"
        assert mass_ortho < 1e-11, "Mass orthogonality failed!"
    print("Beam FEA formulation mathematically verified under condition-number-aware bounds.")

def audit_pauli_mapping():
    print("\n" + "=" * 60)
    print(" PAULI MAPPING RECONSTRUCTION ACCURACY")
    
    E, I, rho, A, L = 200e9, 8.33e-6, 7850.0, 0.01, 1.0
    for n_elem in [2, 4, 8]:
        K, M = assemble_beam(n_elem, E, I, rho, A, L)
        K_red, M_red, _ = apply_simply_supported_bc(K, M, n_elem)
        K_op, M_op, K_scale, M_scale, n_qubits = build_generalized_operators(K_red, M_red)
        
        # Reconstruct matrix from Pauli operator
        K_mat_recon = K_op.to_matrix()
        M_mat_recon = M_op.to_matrix()
        
        # Check submatrix corresponds to K_red / K_scale
        n = K_red.shape[0]
        K_target = K_red / K_scale
        M_target = M_red / M_scale
        
        err_K = np.linalg.norm(K_mat_recon[:n, :n] - K_target) / np.linalg.norm(K_target)
        err_M = np.linalg.norm(M_mat_recon[:n, :n] - M_target) / np.linalg.norm(M_target)
        
        print(f"[{n_qubits} Qubits / {n} DOFs] Pauli Terms: K={len(K_op)}, M={len(M_op)} | Recon Error K: {err_K:.2e} | Recon Error M: {err_M:.2e}")
        assert err_K < 1e-14, "K Pauli reconstruction error too high!"
        assert err_M < 1e-14, "M Pauli reconstruction error too high!"
    print("Pauli decomposition and scaling mathematically verified.")

if __name__ == '__main__':
    audit_beam_mathematics()
    audit_pauli_mapping()
