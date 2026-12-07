import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
"""
NISQ Noise & Finite-Shot Sensitivity Study for Structural Modal Analysis.

Investigates:
1. Impact of finite sampling shots (512, 1024, 2048, 4096, 8192) on frequency estimation.
2. Structural damage (crack) detection under realistic quantum shot noise.
3. Demonstrates statistical resolvability of frequency shifts with error bars.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import pandas as pd

from src.fea import assemble_beam, apply_simply_supported_bc, classical_modal_analysis, beam_element_stiffness, beam_element_mass
from src.quantum_setup import build_structural_hamiltonian
from src.ansatz import symmetric_ansatz
from qiskit_aer.primitives import EstimatorV2
from scipy.optimize import minimize

NAVY = "#1A2151"
BLUE = "#0D6EFD"
CORAL = "#E65100"
GREEN = "#0A7C59"


def run_shot_sensitivity_study():
    os.makedirs('results', exist_ok=True)
    print("RUNNING NISQ FINITE-SHOT AND NOISE SENSITIVITY STUDY")

    # 1. Undamaged Beam FEA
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
    omega_ref = omega_exact[0]
    exact_energy = (omega_ref**2) / H_scale

    ansatz = symmetric_ansatz(num_qubits=2, reps=2)
    n_params = ansatz.num_parameters

    # Pre-converge optimal parameters using noiseless statevector
    from src.vqe_runner import VQEStructuralSolver
    base_solver = VQEStructuralSolver(hamiltonian, ansatz, optimizer_name='COBYLA', maxiter=300, H_scale=H_scale)
    base_res = base_solver._run_single_vqe(np.zeros(n_params), optimizer_name='COBYLA')
    opt_params = base_res['optimal_point']

    # -------------------------------------------------------------
    # PART 1: Shot Noise vs Precision
    # -------------------------------------------------------------
    shot_counts = [256, 512, 1024, 2048, 4096, 8192]
    n_trials = 8
    shot_results = []

    print("\n--- Measuring shot noise variance across sample sizes ---")
    estimator_shot = EstimatorV2()

    for shots in shot_counts:
        estimates = []
        for trial in range(n_trials):
            # Run EstimatorV2 with precision ~ 1/sqrt(shots)
            job = estimator_shot.run([(ansatz, hamiltonian, opt_params)], precision=1.0 / np.sqrt(shots))
            pub_res = job.result()
            try:
                ev = pub_res[0].data.evs.item().real
            except AttributeError:
                ev = pub_res[0].data.evs.real

            omega_est = np.sqrt(abs(ev * H_scale))
            estimates.append(omega_est)

        mean_omega = np.mean(estimates)
        std_omega = np.std(estimates)
        err_pct = abs(mean_omega - omega_ref) / omega_ref * 100

        shot_results.append({
            'shots': shots,
            'mean_omega': mean_omega,
            'std_omega': std_omega,
            'err_pct': err_pct
        })
        print(f"Shots: {shots:5d} | Mean: {mean_omega:.2f} rad/s | Std: {std_omega:.2f} | Rel Err: {err_pct:.3f}%")

    df_shots = pd.DataFrame(shot_results)
    df_shots.to_csv('results/shot_noise_analysis.csv', index=False)

    # -------------------------------------------------------------
    # PART 2: Structural Damage Detection under 1024 and 4096 Shots
    # -------------------------------------------------------------
    damage_levels = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    fixed_shots = 1024
    damage_results = []

    print("\n--- Measuring damage-induced frequency shifts under shot noise ---")
    for d in damage_levels:
        # Damaged element stiffness
        EI_vals = [E * I * (1.0 - d), E * I]
        L_e = L / n_elem
        rhoA = rho * A

        K_d = np.zeros((2*(n_elem+1), 2*(n_elem+1)))
        M_d = np.zeros((2*(n_elem+1), 2*(n_elem+1)))
        for elem in range(n_elem):
            k_e = beam_element_stiffness(EI_vals[elem], L_e)
            m_e = beam_element_mass(rhoA, L_e)
            dofs = [2*elem, 2*elem+1, 2*elem+2, 2*elem+3]
            for il, ig in enumerate(dofs):
                for jl, jg in enumerate(dofs):
                    K_d[ig, jg] += k_e[il, jl]
                    M_d[ig, jg] += m_e[il, jl]

        fixed_dofs = [0, 2*n_elem]
        free_dofs = [i for i in range(2*(n_elem+1)) if i not in fixed_dofs]
        Kd_red = K_d[np.ix_(free_dofs, free_dofs)]
        Md_red = M_d[np.ix_(free_dofs, free_dofs)]

        omega_cl, _ = classical_modal_analysis(Kd_red, Md_red)
        exact_d_omega = omega_cl[0]

        Hd_norm, ham_d, _, Hd_scale = build_structural_hamiltonian(Kd_red, Md_red)

        # Evaluate with 1024 shots over multiple trials
        d_trials = []
        for _ in range(6):
            job = estimator_shot.run([(ansatz, ham_d, opt_params)], precision=1.0 / np.sqrt(fixed_shots))
            pub_res = job.result()
            try:
                ev = pub_res[0].data.evs.item().real
            except AttributeError:
                ev = pub_res[0].data.evs.real
            d_trials.append(np.sqrt(abs(ev * Hd_scale)))

        mean_d = np.mean(d_trials)
        std_d = np.std(d_trials)

        damage_results.append({
            'damage_pct': d * 100,
            'omega_classical': exact_d_omega,
            'omega_noisy_mean': mean_d,
            'omega_noisy_std': std_d,
            'freq_shift_pct': (omega_ref - exact_d_omega) / omega_ref * 100,
            'noisy_detected_shift_pct': (omega_ref - mean_d) / omega_ref * 100
        })
        print(f"Damage {d*100:4.0f}% | Classical: {exact_d_omega:.2f} rad/s | Noisy VQE: {mean_d:.2f} ± {std_d:.2f} rad/s")

    df_damage = pd.DataFrame(damage_results)
    df_damage.to_csv('results/damage_detection_noisy.csv', index=False)

    # ============================================================
    # FIGURE 1: Shot Noise Standard Error vs 1/sqrt(N)
    # ============================================================
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.errorbar(df_shots['shots'], df_shots['mean_omega'], yerr=df_shots['std_omega'],
                fmt='o-', color=BLUE, ecolor=CORAL, elinewidth=2, capsize=5, capthick=1.5,
                markersize=7, label='VQE Frequency Estimate (Mean ± $1\\sigma$)')
    ax.axhline(omega_ref, color='black', linestyle='--', linewidth=1.5,
               label=f'Classical Exact ({omega_ref:.2f} rad/s)')

    ax.set_xscale('log')
    ax.set_xlabel("Number of Quantum Measurement Shots ($N_{\\text{shots}}$)", fontsize=11, fontweight='bold')
    ax.set_ylabel("Natural Frequency $\\omega_1$ (rad/s)", fontsize=11, fontweight='bold')
    ax.set_title("VQE Frequency Convergence under Quantum Shot Noise",
                 fontsize=12, fontweight='bold', color=NAVY, pad=12)
    ax.grid(True, which='both', linestyle='--', alpha=0.4)
    ax.legend(fontsize=10, loc='upper right', framealpha=0.95)
    plt.tight_layout()
    fig.savefig('results/noise_impact_frequencies.png', dpi=300)
    plt.close()
    print("[OK] Saved: results/noise_impact_frequencies.png")

    # ============================================================
    # FIGURE 2: Damage Detection under Realistic Shot Noise
    # ============================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    # Subplot 1: Frequency vs Damage
    ax1.plot(df_damage['damage_pct'], df_damage['omega_classical'], 'k--',
             linewidth=2.0, label='Classical Ground Truth')
    ax1.errorbar(df_damage['damage_pct'], df_damage['omega_noisy_mean'],
                 yerr=df_damage['omega_noisy_std'], fmt='s-', color=CORAL,
                 ecolor=NAVY, elinewidth=2, capsize=5, markersize=6,
                 label='Noisy VQE ($N_{\\text{shots}}=1024$)')
    ax1.set_xlabel("Stiffness Reduction in Element 1 (%)", fontsize=11, fontweight='bold')
    ax1.set_ylabel("Fundamental Frequency (rad/s)", fontsize=11, fontweight='bold')
    ax1.set_title("Damage Detection via Frequency Shift", fontsize=11, fontweight='bold', color=NAVY)
    ax1.grid(True, linestyle='--', alpha=0.4)
    ax1.legend(fontsize=9.5, loc='upper right')

    # Subplot 2: Relative Frequency Shift
    ax2.plot(df_damage['damage_pct'], df_damage['freq_shift_pct'], 'k--',
             linewidth=2.0, label='Theoretical Shift (%)')
    ax2.plot(df_damage['damage_pct'], df_damage['noisy_detected_shift_pct'], 'o-',
             color=GREEN, linewidth=2.0, markersize=6, label='Detected Shift (%)')
    ax2.fill_between(df_damage['damage_pct'],
                     df_damage['noisy_detected_shift_pct'] - (df_damage['omega_noisy_std']/omega_ref)*100,
                     df_damage['noisy_detected_shift_pct'] + (df_damage['omega_noisy_std']/omega_ref)*100,
                     color=GREEN, alpha=0.2, label='$\\pm 1\\sigma$ Confidence Bound')

    ax2.set_xlabel("Stiffness Reduction in Element 1 (%)", fontsize=11, fontweight='bold')
    ax2.set_ylabel("Frequency Reduction ($\\Delta \\omega / \\omega_0$) [%]", fontsize=11, fontweight='bold')
    ax2.set_title("Defect Resolvability in NISQ Regime", fontsize=11, fontweight='bold', color=NAVY)
    ax2.grid(True, linestyle='--', alpha=0.4)
    ax2.legend(fontsize=9.5, loc='upper left')

    plt.suptitle("Structural Health Monitoring: Quantum Defect Sensitivity",
                 fontsize=12, fontweight='bold', color=NAVY, y=1.02)
    plt.tight_layout()
    fig.savefig('results/damage_detection_under_noise.png', dpi=300)
    plt.close()
    print("[OK] Saved: results/damage_detection_under_noise.png")


if __name__ == "__main__":
    run_shot_sensitivity_study()
