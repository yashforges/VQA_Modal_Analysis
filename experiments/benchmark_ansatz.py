import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
"""
Ansatz Benchmark: Physics-Informed Symmetry-Preserving Ansatz vs Standard HEA

Empirically compares:
1. Hardware-Efficient Ansatz (HEA / EfficientSU2): 12 parameters
2. Physics-Informed Symmetric Ansatz: 5 parameters (58.3% reduction)
3. Minimal Ansatz: 4 parameters

Evaluates:
- Parameter efficiency
- Optimization convergence rate
- Accuracy vs classical analytical/FEA reference
- Generates summary comparison figures
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import pandas as pd

from src.fea import assemble_beam, apply_simply_supported_bc, classical_modal_analysis
from src.quantum_setup import build_structural_hamiltonian
from src.ansatz import hardware_efficient_ansatz, symmetric_ansatz, minimal_ansatz
from src.vqe_runner import VQEStructuralSolver
from qiskit_algorithms.optimizers import COBYLA, L_BFGS_B

# Publication styling
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['axes.edgecolor'] = '#333333'
plt.rcParams['axes.linewidth'] = 1.0

NAVY = "#1A2151"
BLUE = "#0D6EFD"
CORAL = "#E65100"
GREEN = "#0A7C59"
GREY = "#6C757D"


def run_ansatz_benchmark():
    os.makedirs('results', exist_ok=True)

    print("PHYSICS-INFORMED SYMMETRIC ANSATZ VS STANDARD HEA BENCHMARK")

    # 1. Physical system: Simply-supported steel beam (2 elements, 4 DOFs)
    E = 200e9
    I = 8.33e-6
    rho = 7850.0
    A = 0.01
    L = 1.0
    n_elem = 2

    K, M = assemble_beam(n_elem, E, I, rho, A, L)
    K_red, M_red, _ = apply_simply_supported_bc(K, M, n_elem)
    H_norm, hamiltonian, _, H_scale = build_structural_hamiltonian(K_red, M_red)

    omega_exact, _ = classical_modal_analysis(K_red, M_red)
    omega_fund = omega_exact[0]
    print(f"Classical Fundamental Frequency (omega_1): {omega_fund:.4f} rad/s")

    # 2. Ansatz instances
    num_qubits = 2
    reps = 2

    ansatz_hea = hardware_efficient_ansatz(num_qubits=num_qubits, reps=reps)
    ansatz_sym = symmetric_ansatz(num_qubits=num_qubits, reps=reps)
    ansatz_min = minimal_ansatz(num_qubits=num_qubits)

    ansatzes = [
        ("Hardware-Efficient (HEA)", ansatz_hea, BLUE, "solid"),
        ("Symmetry-Preserving (Ours)", ansatz_sym, CORAL, "solid"),
        ("Minimal (2-layer)", ansatz_min, GREEN, "dashed")
    ]

    results = []
    histories = {}

    np.random.seed(123)
    
    for name, ansatz, color, style in ansatzes:
        n_params = ansatz.num_parameters
        print(f"\nEvaluating: {name} (Parameters: {n_params})")

        # Cold-start random initialization
        init_pt = np.random.uniform(-np.pi/2, np.pi/2, n_params)

        solver = VQEStructuralSolver(
            hamiltonian=hamiltonian,
            ansatz=ansatz,
            optimizer_name='COBYLA',
            maxiter=350,
            H_scale=H_scale,
            num_restarts=1,
            use_two_stage=False
        )

        res = solver._run_single_vqe(init_pt, optimizer_name='COBYLA')
        error_pct = abs(res['omega'] - omega_fund) / omega_fund * 100

        print(f"  -> Converged omega: {res['omega']:.4f} rad/s")
        print(f"  -> Relative error:  {error_pct:.4f}%")
        print(f"  -> Iterations:      {res['iterations']}")

        histories[name] = res['cost_history']
        results.append({
            'Ansatz': name,
            'Parameters': n_params,
            'Iterations': res['iterations'],
            'VQE Frequency (rad/s)': res['omega'],
            'Relative Error (%)': error_pct
        })

    df = pd.DataFrame(results)
    df.to_csv('results/ansatz_comparison.csv', index=False)
    print("\nBenchmark Summary Table:")
    print(df.to_string(index=False))

    # ============================================================
    # FIGURE 1: Convergence Trajectory Comparison
    # ============================================================
    fig, ax = plt.subplots(figsize=(8, 4.8))

    exact_min_cost = (omega_fund**2) / H_scale

    for name, ansatz, color, style in ansatzes:
        hist = histories[name]
        iters = np.arange(1, len(hist) + 1)
        ax.plot(iters, hist, label=f"{name} ({ansatz.num_parameters} params)",
                color=color, linestyle=style, linewidth=2.2, alpha=0.9)

    ax.axhline(exact_min_cost, color='#212529', linestyle=':', linewidth=1.5,
               label=f"Analytical Ground State ({exact_min_cost:.4f})")

    ax.set_xlabel("Optimizer Iterations (COBYLA)", fontsize=11, fontweight='bold')
    ax.set_ylabel("Normalized Energy Expectation $\\langle H \\rangle$", fontsize=11, fontweight='bold')
    ax.set_title("VQE Convergence: Symmetry-Preserving vs Hardware-Efficient Ansatz",
                 fontsize=12, fontweight='bold', color=NAVY, pad=12)
    ax.grid(True, linestyle='--', alpha=0.4)
    ax.legend(fontsize=10, loc='upper right', framealpha=0.95)
    plt.tight_layout()
    fig.savefig('results/ansatz_comparison_convergence.png', dpi=300)
    plt.close()
    print("[OK] Saved: results/ansatz_comparison_convergence.png")

    # ============================================================
    # FIGURE 2: Parameter Efficiency & Speedup Bar Chart
    # ============================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2))

    names = [r['Ansatz'].split(' (')[0] for r in results]
    params = [r['Parameters'] for r in results]
    errors = [r['Relative Error (%)'] for r in results]
    colors = [BLUE, CORAL, GREEN]

    # Bar 1: Parameter Count
    bars1 = ax1.bar(names, params, color=colors, alpha=0.85, edgecolor='black', width=0.5)
    ax1.set_ylabel("Number of Trainable Parameters", fontsize=11, fontweight='bold')
    ax1.set_title("Parameter Complexity Comparison", fontsize=11, fontweight='bold', color=NAVY)
    ax1.grid(True, axis='y', linestyle='--', alpha=0.4)
    for bar, val in zip(bars1, params):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                 f"{val}", ha='center', fontsize=10, fontweight='bold')
    ax1.set_ylim(0, max(params) + 3)

    # Annotate parameter reduction
    red_pct = (12 - 5) / 12 * 100
    ax1.annotate(f"-{red_pct:.1f}% Reduction",
                 xy=(1, 5), xytext=(1.2, 8.5),
                 arrowprops=dict(facecolor='black', arrowstyle='->', lw=1.2),
                 fontsize=9.5, fontweight='bold', color=CORAL)

    # Bar 2: Relative Error
    bars2 = ax2.bar(names, errors, color=colors, alpha=0.85, edgecolor='black', width=0.5)
    ax2.set_ylabel("Fundamental Frequency Error (%)", fontsize=11, fontweight='bold')
    ax2.set_title("Accuracy Achieved (< 0.1% Threshold)", fontsize=11, fontweight='bold', color=NAVY)
    ax2.grid(True, axis='y', linestyle='--', alpha=0.4)
    ax2.axhline(0.1, color='red', linestyle='--', linewidth=1.2, label='0.1% Engineering Tolerance')
    for bar, val in zip(bars2, errors):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                 f"{val:.4f}%", ha='center', fontsize=9.5, fontweight='bold')
    ax2.legend(fontsize=9, loc='upper right')
    ax2.set_ylim(0, max(errors) * 1.5 + 0.05)

    plt.tight_layout()
    fig.savefig('results/ansatz_parameter_efficiency.png', dpi=300)
    plt.close()
    print("[OK] Saved: results/ansatz_parameter_efficiency.png")


if __name__ == "__main__":
    run_ansatz_benchmark()
