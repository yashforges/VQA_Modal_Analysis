"""
Repaired Eigensolver Module: Generalized Rayleigh VQE with Exact Symmetry Confinement.
Solves K phi = lambda M phi without classical matrix inversion, using exact subspace confinement
guaranteed by the mechanics-specific reflection basis V_mech.
"""
import numpy as np
from scipy.optimize import minimize
from qiskit.quantum_info import Statevector

from src.symmetry_operator import build_parity_operator, compute_parity_eigenbasis
from src.symmetry_circuit import build_exact_symmetry_circuit

class RepairedVQGESolver:
    """
    Generalized Rayleigh Variational Quantum Eigensolver with Exact Subspace Confinement.
    Minimizes R(theta) = <psi(theta)| K |psi(theta)> / <psi(theta)| M |psi(theta)>
    with state space analytically confined to the specified kinematic parity sector.
    """
    def __init__(self, K_red, M_red, n_qubits, reps=3, mode_parity=1, deflation_modes=None, deflation_penalty=500.0):
        self.K_red = K_red
        self.M_red = M_red
        self.n_qubits = n_qubits
        self.reps = reps
        self.mode_parity = mode_parity
        self.deflation_modes = deflation_modes or []
        self.deflation_penalty = deflation_penalty
        
        # Spectral scaling
        self.K_scale = float(np.max(np.abs(np.linalg.eigvalsh(K_red))))
        self.M_scale = float(np.max(np.abs(np.linalg.eigvalsh(M_red))))
        self.K_norm = K_red / self.K_scale
        self.M_norm = M_red / self.M_scale
        
        # Build symmetry operator and eigenbasis
        n_elem = 2 ** (n_qubits - 1)
        self.T = build_parity_operator(n_elem)
        self.V, _ = compute_parity_eigenbasis(self.T)
        
        # Compile exact symmetry-confined circuit
        self.qc, self.n_params = build_exact_symmetry_circuit(
            num_qubits=n_qubits,
            V_basis=self.V,
            reps=reps,
            mode_parity=mode_parity
        )
        
        self.cost_history = []
        self.eval_count = 0
        
    def rayleigh_objective(self, params):
        self.eval_count += 1
        sv = Statevector(self.qc.assign_parameters(params)).data
        k_val = float(np.real(sv.conj().T @ self.K_norm @ sv))
        m_val = float(np.real(sv.conj().T @ self.M_norm @ sv))
        if m_val < 1e-8:
            return 1e6
        r_val = k_val / m_val
        
        # Add mass-orthogonal deflation penalty for intra-sector excited states
        penalty = 0.0
        for phi_prev in self.deflation_modes:
            m_prev = float(np.real(phi_prev.conj().T @ self.M_norm @ phi_prev))
            if m_prev > 1e-12:
                overlap = float(abs(phi_prev.conj().T @ self.M_norm @ sv)**2) / (m_prev * m_val)
                penalty += self.deflation_penalty * overlap
                
        total_cost = r_val + penalty
        self.cost_history.append(total_cost)
        return total_cost

    def solve(self, initial_point=None, maxiter=500, tol=1e-12, method='L-BFGS-B', n_restarts=1):
        best_res = None
        best_r_opt = float('inf')
        best_x = None
        
        starts = []
        if initial_point is not None:
            starts.append(initial_point)
        else:
            starts.append(np.zeros(self.n_params))
            
        for s in range(1, n_restarts):
            np.random.seed(42 + s * 137)
            starts.append(np.random.uniform(-np.pi, np.pi, self.n_params))
            
        for x0 in starts:
            self.cost_history = []
            self.eval_count = 0
            res = minimize(
                self.rayleigh_objective,
                x0,
                method=method,
                options={'maxiter': maxiter, 'ftol': tol}
            )
            # Evaluate pure Rayleigh quotient without penalty at convergence point
            sv_test = Statevector(self.qc.assign_parameters(res.x)).data
            k_test = float(np.real(sv_test.conj().T @ self.K_norm @ sv_test))
            m_test = float(np.real(sv_test.conj().T @ self.M_norm @ sv_test))
            r_test = k_test / max(m_test, 1e-12)
            
            # Penalized objective check
            if res.fun < best_r_opt:
                best_r_opt = float(res.fun)
                best_res = res
                best_x = res.x
                
        res = best_res
        sv_opt = Statevector(self.qc.assign_parameters(best_x)).data
        k_opt = float(np.real(sv_opt.conj().T @ self.K_norm @ sv_opt))
        m_opt = float(np.real(sv_opt.conj().T @ self.M_norm @ sv_opt))
        r_pure = k_opt / max(m_opt, 1e-12)
        
        lam_opt = r_pure * (self.K_scale / self.M_scale)
        omega_opt = float(np.sqrt(max(0.0, lam_opt)))
        mode_shape = np.real(sv_opt)
        
        return {
            'omega': omega_opt,
            'lambda': lam_opt,
            'rayleigh_quotient': r_pure,
            'optimal_parameters': res.x,
            'mode_shape': mode_shape,
            'success': bool(res.success),
            'nfev': int(res.nfev),
            'nit': int(res.nit) if hasattr(res, 'nit') else self.eval_count,
            'cost_history': self.cost_history
        }

    @staticmethod
    def solve_multi_mode(K_red, M_red, n_qubits, reps=2, num_modes=4):
        """
        Solves for the first num_modes (Mode 1, Mode 2, Mode 3, Mode 4)
        using alternating parity sectors and intra-sector mass-orthogonal deflation.
        """
        results = []
        even_modes = []
        odd_modes = []
        
        for m in range(num_modes):
            # Parity alternates: Mode 1 (+1 Even), Mode 2 (-1 Odd), Mode 3 (+1 Even), Mode 4 (-1 Odd)
            parity = 1 if (m % 2 == 0) else -1
            deflation = even_modes if parity == 1 else odd_modes
            
            solver = RepairedVQGESolver(
                K_red, M_red, n_qubits, reps=reps, mode_parity=parity,
                deflation_modes=deflation, deflation_penalty=500.0
            )
            restarts = 1 if len(deflation) == 0 else 5
            res = solver.solve(method='L-BFGS-B', n_restarts=restarts)
            results.append(res)
            
            if parity == 1:
                even_modes.append(res['mode_shape'])
            else:
                odd_modes.append(res['mode_shape'])
                
        return results

