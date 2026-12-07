"""
Unit checks for T_mech involution, commutation invariants, and parity subspace confinement.
Tests:
1. Involution: ||T^2 - I||
2. Commutation: ||[K, T]||, ||[M, T]||
3. Subspace Confinement: <T> expectation and leakage for genuine QuantumCircuit
4. Mode parity separation (+1 for Mode 1, -1 for Mode 2)
Outputs:
results/repaired/symmetry_validation_results.csv
"""
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np
import pandas as pd
from qiskit.quantum_info import Statevector

from src.fea import assemble_beam, apply_simply_supported_bc, classical_modal_analysis
from src.symmetry_operator import build_parity_operator, compute_parity_eigenbasis
from src.symmetry_circuit import build_exact_symmetry_circuit

def test_symmetry_system():
    print(" RIGOROUS TESTING OF SYMMETRY CIRCUIT VERIFICATION")
    
    E, I, rho, A, L = 200e9, 8.33e-6, 7850.0, 0.01, 1.0
    os.makedirs('results/repaired', exist_ok=True)
    records = []
    
    for n_qubits in [2, 3, 4]:
        n_elem = 2 ** (n_qubits - 1)
        dofs = 2 * n_elem
        
        K, M = assemble_beam(n_elem, E, I, rho, A, L)
        K_red, M_red, _ = apply_simply_supported_bc(K, M, n_elem)
        T = build_parity_operator(n_elem)
        
        # 1. Algebraic Invariants
        involution_err = float(np.linalg.norm(T @ T - np.eye(dofs)))
        comm_K = float(np.linalg.norm(K_red @ T - T @ K_red) / np.linalg.norm(K_red))
        comm_M = float(np.linalg.norm(M_red @ T - T @ M_red) / np.linalg.norm(M_red))
        
        # 2. Basis Diagonalization
        V, eigvals_sorted = compute_parity_eigenbasis(T)
        diag_err = float(np.linalg.norm(V.T @ T @ V - np.diag(eigvals_sorted)))
        
        # 3. Test Even Parity Circuit (Mode 1: mode_parity=+1)
        qc_even, n_params_even = build_exact_symmetry_circuit(n_qubits, V, reps=2, mode_parity=1)
        
        np.random.seed(42 + n_qubits)
        even_expectations = []
        n_samples = 100
        for _ in range(n_samples):
            params = np.random.uniform(-np.pi, np.pi, n_params_even)
            sv = Statevector(qc_even.assign_parameters(params)).data
            exp_val = float(np.real(sv.conj().T @ T @ sv))
            even_expectations.append(exp_val)
            
        even_exp_arr = np.array(even_expectations)
        even_leakage = float(np.mean(abs(even_exp_arr - 1.0) > 1e-10) * 100.0)
        max_even_dev = float(np.max(np.abs(even_exp_arr - 1.0)))
        
        # 4. Test Odd Parity Circuit (Mode 2: mode_parity=-1)
        qc_odd, n_params_odd = build_exact_symmetry_circuit(n_qubits, V, reps=2, mode_parity=-1)
        odd_expectations = []
        for _ in range(n_samples):
            params = np.random.uniform(-np.pi, np.pi, n_params_odd)
            sv = Statevector(qc_odd.assign_parameters(params)).data
            exp_val = float(np.real(sv.conj().T @ T @ sv))
            odd_expectations.append(exp_val)
            
        odd_exp_arr = np.array(odd_expectations)
        odd_leakage = float(np.mean(abs(odd_exp_arr - (-1.0)) > 1e-10) * 100.0)
        max_odd_dev = float(np.max(np.abs(odd_exp_arr - (-1.0))))
        
        print(f"[{n_qubits} Qubits / {dofs:2d} DOFs] Involution: {involution_err:.1e} | [K,T]: {comm_K:.1e} | [M,T]: {comm_M:.1e}")
        print(f"      Mode 1 Circuit: <T> = {np.mean(even_exp_arr):.6f} | Max Dev: {max_even_dev:.1e} | Leakage: {even_leakage:.1f}%")
        print(f"      Mode 2 Circuit: <T> = {np.mean(odd_exp_arr):.6f} | Max Dev: {max_odd_dev:.1e} | Leakage: {odd_leakage:.1f}%")
        
        assert involution_err < 1e-14, "Involution test failed!"
        assert comm_K < 1e-14, "K commutation test failed!"
        assert comm_M < 1e-14, "M commutation test failed!"
        assert diag_err < 1e-14, "V diagonalization failed!"
        assert max_even_dev < 1e-13, f"Even circuit leakage detected: {max_even_dev}"
        assert max_odd_dev < 1e-13, f"Odd circuit leakage detected: {max_odd_dev}"
        
        records.append({
            'n_qubits': n_qubits,
            'dofs': dofs,
            'involution_error': involution_err,
            'comm_K_error': comm_K,
            'comm_M_error': comm_M,
            'v_diag_error': diag_err,
            'n_params_subspace': n_params_even,
            'even_circuit_mean_T': float(np.mean(even_exp_arr)),
            'even_circuit_max_dev': max_even_dev,
            'even_subspace_leakage_pct': even_leakage,
            'odd_circuit_mean_T': float(np.mean(odd_exp_arr)),
            'odd_circuit_max_dev': max_odd_dev,
            'odd_subspace_leakage_pct': odd_leakage
        })
        
    df = pd.DataFrame(records)
    out_csv = 'results/repaired/symmetry_validation_results.csv'
    df.to_csv(out_csv, index=False)
    print(f"\n[OK] Repaired symmetry validation passed across all qubits!")
    print(f"[OK] Saved results to {out_csv}")

if __name__ == '__main__':
    test_symmetry_system()
