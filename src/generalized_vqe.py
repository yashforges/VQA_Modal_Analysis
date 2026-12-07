"""
Generalized Variational Quantum Eigensolver (VQGE) via Rayleigh Quotient.

Solves the generalized eigenvalue problem:
    K * phi = lambda * M * phi   (where lambda = omega^2)
directly by minimizing the Rayleigh quotient:
    R(theta) = <psi(theta)| K |psi(theta)> / <psi(theta)| M |psi(theta)>

This formulation avoids the classical O(N^3) computation of M^(-1/2) and
M^(-1/2) K M^(-1/2), evaluating <K> and <M> independently as quantum observables.
"""

import numpy as np
from scipy.optimize import minimize
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit_aer.primitives import EstimatorV2
from qiskit.circuit import QuantumCircuit


def build_generalized_operators(K_red, M_red):
    """
    Decompose K and M independently into Pauli strings.
    
    Parameters
    ----------
    K_red : ndarray
        Reduced stiffness matrix (n x n)
    M_red : ndarray
        Reduced mass matrix (n x n)
        
    Returns
    -------
    K_op : SparsePauliOp
        Stiffness operator in Pauli basis
    M_op : SparsePauliOp
        Mass operator in Pauli basis
    K_scale : float
        Spectral scaling factor for K
    M_scale : float
        Spectral scaling factor for M
    n_qubits : int
        Number of qubits required
    """
    n = K_red.shape[0]
    n_qubits = int(np.ceil(np.log2(n)))
    padded_size = 2 ** n_qubits
    
    # Spectral scales
    K_scale = np.max(np.abs(np.linalg.eigvalsh(K_red)))
    M_scale = np.max(np.abs(np.linalg.eigvalsh(M_red)))
    
    K_norm = K_red / K_scale
    M_norm = M_red / M_scale
    
    # Pad to power-of-2 dimension if needed
    if padded_size != n:
        # Padded penalty ensures spurious modes have high Rayleigh quotient
        K_padded = np.eye(padded_size) * 5.0
        M_padded = np.eye(padded_size) * 0.1
        K_padded[:n, :n] = K_norm
        M_padded[:n, :n] = M_norm
        K_norm = K_padded
        M_norm = M_padded

    # Symmetrize
    K_norm = 0.5 * (K_norm + K_norm.T)
    M_norm = 0.5 * (M_norm + M_norm.T)

    K_op = SparsePauliOp.from_operator(K_norm)
    M_op = SparsePauliOp.from_operator(M_norm)

    return K_op, M_op, K_scale, M_scale, n_qubits


class GeneralizedRayleighVQE:
    """
    Solves generalized eigenvalue problem min <psi|K|psi>/<psi|M|psi>
    using Qiskit EstimatorV2 or exact statevector calculations.
    """

    def __init__(self, K_op, M_op, K_scale, M_scale, ansatz, use_exact_statevector=True):
        self.K_op = K_op
        self.M_op = M_op
        self.K_scale = K_scale
        self.M_scale = M_scale
        self.ansatz = ansatz
        self.use_exact_statevector = use_exact_statevector
        
        self.cost_history = []
        self.eval_count = 0
        self.estimator = EstimatorV2() if not use_exact_statevector else None

    def cost_function(self, params):
        """Evaluate the generalized Rayleigh quotient R(params)."""
        self.eval_count += 1
        
        if self.use_exact_statevector:
            # Bind parameters to circuit
            bound_qc = self.ansatz.assign_parameters(params)
            sv = Statevector(bound_qc)
            
            # Compute expectation values: <psi|K|psi> and <psi|M|psi>
            exp_K = sv.expectation_value(self.K_op).real
            exp_M = sv.expectation_value(self.M_op).real
        else:
            bound_qc = self.ansatz.assign_parameters(params)
            job = self.estimator.run([(bound_qc, [self.K_op, self.M_op])])
            pub_result = job.result()
            try:
                evs = pub_result[0].data.evs
                exp_K = evs[0].real
                exp_M = evs[1].real
            except AttributeError:
                exp_K = pub_result.values[0].real
                exp_M = pub_result.values[1].real

        # Regularize denominator to prevent division by zero
        denom = max(exp_M, 1e-8)
        rayleigh_norm = exp_K / denom
        
        self.cost_history.append(rayleigh_norm)
        return rayleigh_norm

    def solve(self, initial_point=None, method='COBYLA', maxiter=300):
        """Minimize the Rayleigh quotient using classical optimization."""
        self.cost_history = []
        self.eval_count = 0

        if initial_point is None:
            np.random.seed(42)
            initial_point = np.random.uniform(-np.pi/2, np.pi/2, self.ansatz.num_parameters)

        res = minimize(
            self.cost_function,
            initial_point,
            method=method,
            options={'maxiter': maxiter}
        )

        opt_rayleigh_norm = res.fun
        # Re-scale back to physical eigenvalue
        lambda_physical = opt_rayleigh_norm * (self.K_scale / self.M_scale)
        omega_vqe = np.sqrt(max(lambda_physical, 0.0))

        # Optimal statevector for mode shape
        bound_qc = self.ansatz.assign_parameters(res.x)
        sv = Statevector(bound_qc)

        return {
            'rayleigh_norm': opt_rayleigh_norm,
            'lambda_physical': lambda_physical,
            'omega': omega_vqe,
            'optimal_params': res.x,
            'mode_shape': sv.data.real,
            'cost_history': self.cost_history,
            'eval_count': self.eval_count,
            'success': res.success
        }


if __name__ == "__main__":
    from fea import assemble_beam, apply_simply_supported_bc, classical_modal_analysis
    from ansatz import symmetric_ansatz, hardware_efficient_ansatz

    print("TESTING GENERALIZED RAYLEIGH QUOTIENT VQE")

    # 1. Classical beam setup
    E = 200e9
    I = 8.33e-6
    rho = 7850.0
    A = 0.01
    L = 1.0
    n_elem = 2

    K, M = assemble_beam(n_elem, E, I, rho, A, L)
    K_red, M_red, free_dofs = apply_simply_supported_bc(K, M, n_elem)

    # Reference classical solve
    omega_ref, phi_ref = classical_modal_analysis(K_red, M_red)
    print(f"Classical Fundamental Frequency (omega_1): {omega_ref[0]:.4f} rad/s")

    # 2. Build independent Pauli operators
    K_op, M_op, K_scale, M_scale, n_qubits = build_generalized_operators(K_red, M_red)
    print(f"K operator terms: {len(K_op)}, M operator terms: {len(M_op)}")
    print("No matrix square root or inversion of M was computed!")

    # 3. Solve with Symmetric Ansatz
    sym_qc = symmetric_ansatz(num_qubits=n_qubits, reps=2)
    solver = GeneralizedRayleighVQE(K_op, M_op, K_scale, M_scale, sym_qc)
    
    res = solver.solve(method='COBYLA', maxiter=300)
    err = abs(res['omega'] - omega_ref[0]) / omega_ref[0] * 100

    print(f"\nGeneralized VQE Result:")
    print(f"  Estimated omega_1: {res['omega']:.4f} rad/s")
    print(f"  Classical omega_1: {omega_ref[0]:.4f} rad/s")
    print(f"  Relative Error:    {err:.4f}%")
    print(f"  Function Evals:    {res['eval_count']}")
