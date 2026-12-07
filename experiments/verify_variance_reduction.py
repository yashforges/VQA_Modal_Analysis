"""
Rigorous Statistical Variance Verification:
Evaluates the true empirical sample variance, standard deviation, and 95% confidence intervals
of Classical Inversion (H_inv = M^(-1/2) K M^(-1/2)) versus Generalized Rayleigh Quotient (R = <K>/<M>)
under matched finite shot budgets (1024, 4096, 16384, 65536 shots) across 500 independent trials.
"""
import sys
import os
import numpy as np
import pandas as pd
from qiskit.quantum_info import SparsePauliOp

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.fea import assemble_beam, apply_simply_supported_bc, classical_modal_analysis

def evaluate_matched_variance(n_qubits=2, n_trials=500):
    print("RIGOROUS ESTIMATOR VARIANCE EVALUATION UNDER MATCHED SHOT BUDGETS")
    
    E, I, rho, A, L = 200e9, 8.33e-6, 7850.0, 0.01, 1.0
    n_elem = 2 ** (n_qubits - 1)
    K, M = assemble_beam(n_elem, E, I, rho, A, L)
    K_red, M_red, _ = apply_simply_supported_bc(K, M, n_elem)
    w_cl, phi_cl = classical_modal_analysis(K_red, M_red)
    w1_true = float(w_cl[0])
    phi1_true = phi_cl[:, 0]
    
    # 1. Classical Inversion Matrix H_inv = M^(-1/2) K M^(-1/2)
    eig_m, vec_m = np.linalg.eigh(M_red)
    M_inv_sqrt = vec_m @ np.diag(1.0 / np.sqrt(eig_m)) @ vec_m.T
    H_inv = M_inv_sqrt @ K_red @ M_inv_sqrt
    
    eig_h, vec_h = np.linalg.eigh(H_inv)
    psi_inv = vec_h[:, 0]
    
    # Normalized ground state in original coordinates
    psi_orig = phi1_true / np.linalg.norm(phi1_true)
    
    # Spectral scaling for Generalized Rayleigh
    K_scale = float(np.max(np.abs(np.linalg.eigvalsh(K_red))))
    M_scale = float(np.max(np.abs(np.linalg.eigvalsh(M_red))))
    K_norm = K_red / K_scale
    M_norm = M_red / M_scale
    
    # Pauli operators
    op_H = SparsePauliOp.from_operator(H_inv)
    op_K = SparsePauliOp.from_operator(K_norm)
    op_M = SparsePauliOp.from_operator(M_norm)
    
    # Exact expectations using op.paulis
    pauli_exp_H = np.array([float(np.real(psi_inv.conj().T @ p.to_matrix() @ psi_inv)) for p in op_H.paulis])
    pauli_exp_K = np.array([float(np.real(psi_orig.conj().T @ p.to_matrix() @ psi_orig)) for p in op_K.paulis])
    pauli_exp_M = np.array([float(np.real(psi_orig.conj().T @ p.to_matrix() @ psi_orig)) for p in op_M.paulis])
    
    pauli_c_H = np.real(op_H.coeffs)
    pauli_c_K = np.real(op_K.coeffs)
    pauli_c_M = np.real(op_M.coeffs)
    
    shot_budgets = [1024, 4096, 16384, 65536]
    records = []
    
    for shots in shot_budgets:
        s_per_pauli_H = max(1, shots // len(op_H))
        s_per_pauli_K = max(1, shots // (len(op_K) + len(op_M)))
        s_per_pauli_M = s_per_pauli_K
        
        w_inv_estimates = []
        w_ray_estimates = []
        
        np.random.seed(100 * shots)
        for trial in range(n_trials):
            # 1. Classical Inversion Shot Sampling
            # Variance per Pauli term: (1 - <P>^2)/s
            sig_H = np.sqrt(np.maximum(0.0, 1.0 - pauli_exp_H**2) / s_per_pauli_H)
            h_meas = np.dot(pauli_c_H, pauli_exp_H + np.random.normal(0, sig_H))
            w_inv_est = np.sqrt(max(0.0, h_meas))
            w_inv_estimates.append(w_inv_est)
            
            # 2. Generalized Rayleigh Shot Sampling
            sig_K = np.sqrt(np.maximum(0.0, 1.0 - pauli_exp_K**2) / s_per_pauli_K)
            sig_M = np.sqrt(np.maximum(0.0, 1.0 - pauli_exp_M**2) / s_per_pauli_M)
            k_meas = np.dot(pauli_c_K, pauli_exp_K + np.random.normal(0, sig_K))
            m_meas = np.dot(pauli_c_M, pauli_exp_M + np.random.normal(0, sig_M))
            m_meas_safe = max(1e-4, m_meas)
            r_meas = (k_meas / m_meas_safe) * (K_scale / M_scale)
            w_ray_est = np.sqrt(max(0.0, r_meas))
            w_ray_estimates.append(w_ray_est)
            
        w_inv_arr = np.array(w_inv_estimates)
        w_ray_arr = np.array(w_ray_estimates)
        
        var_inv = float(np.var(w_inv_arr, ddof=1))
        var_ray = float(np.var(w_ray_arr, ddof=1))
        std_inv = float(np.std(w_inv_arr, ddof=1))
        std_ray = float(np.std(w_ray_arr, ddof=1))
        
        mean_inv = float(np.mean(w_inv_arr))
        mean_ray = float(np.mean(w_ray_arr))
        
        err_inv = float(np.mean(np.abs(w_inv_arr - w1_true) / w1_true * 100.0))
        err_ray = float(np.mean(np.abs(w_ray_arr - w1_true) / w1_true * 100.0))
        
        # 95% Confidence interval for the mean
        ci_inv = (mean_inv - 1.96 * std_inv / np.sqrt(n_trials), mean_inv + 1.96 * std_inv / np.sqrt(n_trials))
        ci_ray = (mean_ray - 1.96 * std_ray / np.sqrt(n_trials), mean_ray + 1.96 * std_ray / np.sqrt(n_trials))
        
        var_ratio = var_inv / max(1e-12, var_ray)
        
        print(f"\n--- Shot Budget: {shots:5d} Total Shots (N_trials={n_trials}) ---")
        print(f"Classical Inv:  Mean = {mean_inv:8.2f} rad/s [95% CI: {ci_inv[0]:.1f}, {ci_inv[1]:.1f}] | Std = {std_inv:8.2f} rad/s | Var = {var_inv:10.2e} | Mean Rel Err = {err_inv:6.2f}%")
        print(f"Rayleigh VQGE:  Mean = {mean_ray:8.2f} rad/s [95% CI: {ci_ray[0]:.1f}, {ci_ray[1]:.1f}] | Std = {std_ray:8.2f} rad/s | Var = {var_ray:10.2e} | Mean Rel Err = {err_ray:6.2f}%")
        print(f"Sample Variance Ratio Var(Inv) / Var(Ray): {var_ratio:.2f}x")
        
        records.append({
            'total_shots': shots,
            'classical_inv_mean_w': mean_inv,
            'classical_inv_ci95_low': ci_inv[0],
            'classical_inv_ci95_high': ci_inv[1],
            'classical_inv_std_w': std_inv,
            'classical_inv_var_w': var_inv,
            'classical_inv_rel_err_pct': err_inv,
            'rayleigh_mean_w': mean_ray,
            'rayleigh_ci95_low': ci_ray[0],
            'rayleigh_ci95_high': ci_ray[1],
            'rayleigh_std_w': std_ray,
            'rayleigh_var_w': var_ray,
            'rayleigh_rel_err_pct': err_ray,
            'empirical_variance_ratio': var_ratio
        })
        
    df = pd.DataFrame(records)
    out_csv = 'results/repaired/matched_shot_variance_results.csv'
    df.to_csv(out_csv, index=False)
    print(f"\n[OK] Rigorous matched shot statistics saved to {out_csv}")
    return df

if __name__ == '__main__':
    evaluate_matched_variance(n_qubits=2, n_trials=500)
