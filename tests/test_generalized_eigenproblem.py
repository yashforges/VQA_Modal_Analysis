"""
Unit checks for Mode 1 and Mode 2 extraction using the symmetry-confined VQGE solver.
Verifies convergence to Mode 1 (even) and Mode 2 (odd) across multi-qubit scales.
"""
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np

from src.fea import assemble_beam, apply_simply_supported_bc, classical_modal_analysis
from src.solver_repaired import RepairedVQGESolver

def test_repaired_solver():
    print("TESTING SYMMETRY-CONFINED VQGE SOLVER ACROSS MULTI-QUBIT SCALES")
    
    E, I, rho, A, L = 200e9, 8.33e-6, 7850.0, 0.01, 1.0
    
    for n_qubits in [2, 3, 4]:
        n_elem = 2 ** (n_qubits - 1)
        dofs = 2 * n_elem
        
        K, M = assemble_beam(n_elem, E, I, rho, A, L)
        K_red, M_red, _ = apply_simply_supported_bc(K, M, n_elem)
        w_classical, modes_classical = classical_modal_analysis(K_red, M_red)
        
        w1_true = float(w_classical[0])
        w2_true = float(w_classical[1])
        
        # 1. Mode 1 (Even Parity = +1)
        solver_mode1 = RepairedVQGESolver(K_red, M_red, n_qubits, reps=3, mode_parity=1)
        res1 = solver_mode1.solve(method='L-BFGS-B')
        err1 = abs(res1['omega'] - w1_true) / w1_true * 100.0
        
        # 2. Mode 2 (Odd Parity = -1)
        solver_mode2 = RepairedVQGESolver(K_red, M_red, n_qubits, reps=3, mode_parity=-1)
        res2 = solver_mode2.solve(method='L-BFGS-B')
        err2 = abs(res2['omega'] - w2_true) / w2_true * 100.0
        
        # 3. Orthogonality between Mode 1 and Mode 2
        phi1 = res1['mode_shape']
        phi2 = res2['mode_shape']
        m_overlap = abs(phi1 @ M_red @ phi2) / (np.sqrt(phi1 @ M_red @ phi1) * np.sqrt(phi2 @ M_red @ phi2))
        
        print(f"[{n_qubits} Qubits / {dofs:2d} DOFs] Mode 1 True: {w1_true:.2f} | VQGE: {res1['omega']:.2f} | Error: {err1:.4f}%")
        print(f"      Mode 2 True: {w2_true:.2f} | VQGE: {res2['omega']:.2f} | Error: {err2:.4f}%")
        print(f"      Cross-Modal Mass Overlap <phi1|M|phi2>: {m_overlap:.2e}")
        
        assert err1 < 0.05, f"Mode 1 error too high on {n_qubits} qubits: {err1}%"
        assert err2 < 0.05, f"Mode 2 error too high on {n_qubits} qubits: {err2}%"
        assert m_overlap < 1e-10, f"Mode 1 and Mode 2 not orthogonal: {m_overlap}"
        
    print("\n[OK] Repaired solver passed across all multi-qubit scales!")

if __name__ == '__main__':
    test_repaired_solver()
