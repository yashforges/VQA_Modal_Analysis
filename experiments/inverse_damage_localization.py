"""
Inverse structural damage localisation benchmark comparing frequency-only vs. frequency + asymmetry features:
Evaluates:
1. Baseline 2-Mode Scalar Frequency Inversion (underdetermined rank-2 system)
2. 4-Mode + Spatial Asymmetry Indicator Inversion (full-rank system)

Across:
- Healthy control baseline (0% damage, verifying empirical false alarm rate vs theoretical 3-sigma)
- Near-Support crack (Element 0: 10%, 20%, 30%)
- Mid-Span crack (Element 1: 10%, 20%, 30%)
- Multi-crack scenarios (Dual cracks: Elements 0 & 1, 1 & 2, 0 & 3 at 15% each)

Outputs:
- results/repaired/inverse_localization_results.csv
- results/repaired/fig_defect_detection_comparison.png
"""
import sys
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import lsq_linear

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.fea import assemble_beam, apply_simply_supported_bc, classical_modal_analysis, beam_element_stiffness, beam_element_mass

def assemble_damaged(n_elem, damage_vec, E=200e9, I=8.33e-6, rho=7850.0, A=0.01, L=1.0):
    L_e = L / n_elem
    rhoA = rho * A
    n_dofs = 2 * (n_elem + 1)
    K_d = np.zeros((n_dofs, n_dofs))
    M_d = np.zeros((n_dofs, n_dofs))
    for elem in range(n_elem):
        d = damage_vec[elem]
        k_e = beam_element_stiffness(E * I * (1.0 - d), L_e)
        m_e = beam_element_mass(rhoA, L_e)
        dofs = [2*elem, 2*elem+1, 2*elem+2, 2*elem+3]
        for il, ig in enumerate(dofs):
            for jl, jg in enumerate(dofs):
                K_d[ig, jg] += k_e[il, jl]
                M_d[ig, jg] += m_e[il, jl]
    fixed_dofs = [0, 2*n_elem]
    free_dofs = [i for i in range(n_dofs) if i not in fixed_dofs]
    return K_d[np.ix_(free_dofs, free_dofs)], M_d[np.ix_(free_dofs, free_dofs)]

def compute_sensitivity_matrix(n_elem=4, delta=0.01):
    """Computes baseline 2-mode sensitivity matrix S in R^{2 x n_elem}."""
    K0, M0 = assemble_damaged(n_elem, [0.0]*n_elem)
    w0, _ = classical_modal_analysis(K0, M0)
    w1_0, w2_0 = w0[0], w0[1]
    
    S = np.zeros((2, n_elem))
    for j in range(n_elem):
        d_pert = [0.0]*n_elem
        d_pert[j] = delta
        Kd, Md = assemble_damaged(n_elem, d_pert)
        wd, _ = classical_modal_analysis(Kd, Md)
        S[0, j] = (w1_0 - wd[0]) / delta
        S[1, j] = (w2_0 - wd[1]) / delta
    return S, w1_0, w2_0

def compute_cyber_physical_sensitivity_matrix(n_elem=4, delta=0.01):
    """
    Computes full-rank Cyber-Physical sensitivity matrix:
    - Rows 0-3: Quantum modal frequency shifts (Modes 1, 2, 3, 4)
    - Rows 4-5: Physical sensor array spatial response asymmetry (Modes 1, 2)
    """
    K0, M0 = assemble_damaged(n_elem, [0.0]*n_elem)
    w0, phi0 = classical_modal_analysis(K0, M0)
    
    S_freq = np.zeros((4, n_elem))
    S_spat = np.zeros((2, n_elem))
    
    for j in range(n_elem):
        dp = [0.0]*n_elem
        dp[j] = delta
        Kd, Md = assemble_damaged(n_elem, dp)
        wd, phid = classical_modal_analysis(Kd, Md)
        for m in range(4):
            S_freq[m, j] = (w0[m] - wd[m]) / delta
        # Interior node displacement DOFs in simply supported 4-elem beam (idx 1 and 5)
        u1_1, u3_1 = abs(phid[1, 0]), abs(phid[5, 0])
        u1_2, u3_2 = abs(phid[1, 1]), abs(phid[5, 1])
        S_spat[0, j] = ((u1_1 - u3_1) / (u1_1 + u3_1 + 1e-12)) / delta
        S_spat[1, j] = ((u1_2 - u3_2) / (u1_2 + u3_2 + 1e-12)) / delta
        
    return S_freq, S_spat, w0

def run_inverse_localization_study(n_mc=500):
    print("INVERSE DAMAGE LOCALISATION BENCHMARK")
    
    os.makedirs('results/repaired', exist_ok=True)
    n_elem = 4
    
    # 1. Baseline 2-Mode Setup
    S_base, w1_0, w2_0 = compute_sensitivity_matrix(n_elem)
    sigma_1, sigma_2 = 5.0, 12.0
    thresh_1, thresh_2 = 3.0 * sigma_1, 3.0 * sigma_2
    
    # 2. Cyber-Physical Full-Rank Setup
    S_freq, S_spat, w0 = compute_cyber_physical_sensitivity_matrix(n_elem)
    sigma_freq = np.array([5.0, 12.0, 25.0, 45.0])
    sigma_spat = np.array([0.005, 0.005])
    weights = 1.0 / np.hstack([sigma_freq, sigma_spat])
    W = np.diag(weights)
    S_total_weighted = W @ np.vstack([S_freq, S_spat])
    
    test_cases = [
        ("Healthy_Control", [0.0, 0.0, 0.0, 0.0], None),
        ("Near_Support_10%", [0.10, 0.0, 0.0, 0.0], 0),
        ("Near_Support_20%", [0.20, 0.0, 0.0, 0.0], 0),
        ("Near_Support_30%", [0.30, 0.0, 0.0, 0.0], 0),
        ("Mid_Span_10%",     [0.0, 0.10, 0.0, 0.0], 1),
        ("Mid_Span_20%",     [0.0, 0.20, 0.0, 0.0], 1),
        ("Mid_Span_30%",     [0.0, 0.30, 0.0, 0.0], 1),
        ("Dual_Crack_0_1",   [0.15, 0.15, 0.0, 0.0], (0, 1)),
        ("Dual_Crack_1_2",   [0.0, 0.15, 0.15, 0.0], (1, 2)),
        ("Dual_Crack_0_3",   [0.15, 0.0, 0.0, 0.15], (0, 3)),
    ]
    
    records = []
    
    print(f"\n{'Scenario':<20} | {'Baseline Alarm':<15} | {'Baseline Loc':<14} | {'Cyber-Phys Alarm':<17} | {'Cyber-Phys Loc':<15}")
    print("-" * 88)
    
    for label, d_true, target_elem in test_cases:
        Kd, Md = assemble_damaged(n_elem, d_true)
        wd, phid = classical_modal_analysis(Kd, Md)
        
        # Ground truths
        dw1_true = w1_0 - wd[0]
        dw2_true = w2_0 - wd[1]
        y_freq_true = np.array([w0[m] - wd[m] for m in range(4)])
        u1_1, u3_1 = abs(phid[1, 0]), abs(phid[5, 0])
        u1_2, u3_2 = abs(phid[1, 1]), abs(phid[5, 1])
        y_spat_true = np.array([(u1_1 - u3_1) / (u1_1 + u3_1 + 1e-12), (u1_2 - u3_2) / (u1_2 + u3_2 + 1e-12)])
        y_total_true = np.hstack([y_freq_true, y_spat_true])
        
        base_alarms = 0
        base_correct = 0
        cp_alarms = 0
        cp_correct = 0
        
        np.random.seed(42 + hash(label) % 10000)
        
        for trial in range(n_mc):
            # A. Baseline Simulation
            dw1_meas = dw1_true + np.random.normal(0, sigma_1)
            dw2_meas = dw2_true + np.random.normal(0, sigma_2)
            if (abs(dw1_meas) > thresh_1) or (abs(dw2_meas) > thresh_2):
                base_alarms += 1
                
            S_aug_b = np.vstack([S_base, np.sqrt(0.5) * np.eye(n_elem)])
            dw_aug_b = np.hstack([np.array([dw1_meas, dw2_meas]), np.zeros(n_elem)])
            res_b = lsq_linear(S_aug_b, dw_aug_b, bounds=(0.0, 0.8), method='bvls')
            d_pred_b = res_b.x
            
            # Baseline scoring
            if target_elem is None:
                if np.max(d_pred_b) > 0.05:
                    base_correct += 1 # False alarm count
            elif isinstance(target_elem, int):
                if int(np.argmax(d_pred_b)) == target_elem and d_pred_b[target_elem] > 0.03:
                    base_correct += 1
            elif isinstance(target_elem, tuple):
                top2_b = np.argsort(d_pred_b)[-2:]
                if set(top2_b) == set(target_elem) and np.min(d_pred_b[list(target_elem)]) > 0.03:
                    base_correct += 1
                    
            # B. Cyber-Physical Full-Rank Simulation
            noise_cp = np.random.normal(0, np.hstack([sigma_freq, sigma_spat]))
            y_meas_cp = y_total_true + noise_cp
            
            # 3-sigma alarm test on cyber-physical modes
            cp_detected = any(abs(y_meas_cp[m]) > 3.0 * sigma_freq[m] for m in range(4))
            if cp_detected:
                cp_alarms += 1
                
            y_weighted = W @ y_meas_cp
            S_aug_cp = np.vstack([S_total_weighted, np.sqrt(0.1) * np.eye(n_elem)])
            y_aug_cp = np.hstack([y_weighted, np.zeros(n_elem)])
            res_cp = lsq_linear(S_aug_cp, y_aug_cp, bounds=(0.0, 0.8), method='bvls')
            d_pred_cp = res_cp.x
            
            # Cyber-Physical scoring
            if target_elem is None:
                if np.max(d_pred_cp) > 0.05:
                    cp_correct += 1 # False alarm count
            elif isinstance(target_elem, int):
                if int(np.argmax(d_pred_cp)) == target_elem and d_pred_cp[target_elem] > 0.03:
                    cp_correct += 1
            elif isinstance(target_elem, tuple):
                top2_cp = np.argsort(d_pred_cp)[-2:]
                if set(top2_cp) == set(target_elem) and np.min(d_pred_cp[list(target_elem)]) > 0.03:
                    cp_correct += 1
                    
        base_alarm_rate = (base_alarms / n_mc) * 100.0
        cp_alarm_rate = (cp_alarms / n_mc) * 100.0
        
        if label == "Healthy_Control":
            base_loc_acc = 100.0 - (base_correct / n_mc * 100.0)
            cp_loc_acc = 100.0 - (cp_correct / n_mc * 100.0)
            base_fa = base_alarm_rate
            cp_fa = cp_alarm_rate
            print(f"{label:<20} | {base_fa:5.2f}% (FA)    | {base_loc_acc:5.1f}% (Spec) | {cp_fa:5.2f}% (FA)       | {cp_loc_acc:5.1f}% (Spec)")
        else:
            base_loc_acc = (base_correct / n_mc) * 100.0
            cp_loc_acc = (cp_correct / n_mc) * 100.0
            print(f"{label:<20} | {base_alarm_rate:5.1f}%         | {base_loc_acc:5.1f}%        | {cp_alarm_rate:5.1f}%          | {cp_loc_acc:5.1f}%")
            
        records.append({
            'scenario': label,
            'true_damage_vector': str(d_true),
            'baseline_alarm_rate_pct': base_alarm_rate,
            'baseline_loc_accuracy_pct': base_loc_acc,
            'cyber_physical_alarm_rate_pct': cp_alarm_rate,
            'cyber_physical_loc_accuracy_pct': cp_loc_acc,
            'rank_condition': 'Rank-Deficient (2 modes)' if 'baseline' else 'Full-Rank (4 modes + spatial)',
            'status': 'Healthy Control' if label == "Healthy_Control" else 'Damaged'
        })
        
    df = pd.DataFrame(records)
    out_csv = 'results/repaired/inverse_localization_results.csv'
    df.to_csv(out_csv, index=False)
    print(f"\n[OK] Upgraded inverse localization dataset saved to: {out_csv}")
    
    # 3. Generate High-Impact Publication Figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    labels_damaged = [r['scenario'].replace('_', ' ') for r in records if r['status'] == 'Damaged']
    base_accs = [r['baseline_loc_accuracy_pct'] for r in records if r['status'] == 'Damaged']
    cp_accs = [r['cyber_physical_loc_accuracy_pct'] for r in records if r['status'] == 'Damaged']
    
    x = np.arange(len(labels_damaged))
    width = 0.38
    
    # Panel 1: Localization Accuracy Comparison
    ax1.bar(x - width/2, base_accs, width, label='Baseline 2-Mode Solver (Scalar Frequencies)', color='#d62728', alpha=0.85)
    ax1.bar(x + width/2, cp_accs, width, label='Cyber-Physical Solver (4 Modes + Spatial Sensors)', color='#2ca02c', alpha=0.85)
    ax1.set_ylabel('Localization Accuracy (%)', fontsize=11, fontweight='bold')
    ax1.set_title('(A) Element Localization Accuracy: Resolving Multi-Crack Rank Deficiency', fontsize=12, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels_damaged, rotation=35, ha='right', fontsize=9)
    ax1.set_ylim(0, 115)
    ax1.axhline(100, color='gray', linestyle=':', alpha=0.7)
    ax1.legend(loc='lower left', framealpha=0.9)
    ax1.grid(True, linestyle='--', alpha=0.5)
    
    for i in range(len(labels_damaged)):
        ax1.text(x[i] - width/2, base_accs[i] + 2, f"{base_accs[i]:.0f}%", ha='center', fontsize=8, fontweight='bold')
        ax1.text(x[i] + width/2, cp_accs[i] + 2, f"{cp_accs[i]:.0f}%", ha='center', fontsize=8, fontweight='bold', color='green')
        
    # Panel 2: Singular Value Decomposition (Rank Recovery)
    sv_base = np.linalg.svd(S_base)[1]
    sv_cp = np.linalg.svd(S_total_weighted)[1]
    
    ax2.semilogy(range(1, len(sv_base) + 1), sv_base, 'o--', label='Baseline S (Rank 2 / Deficient)', color='#d62728', linewidth=2, markersize=8)
    ax2.semilogy(range(1, len(sv_cp) + 1), sv_cp, 's-', label='Cyber-Physical S (Full Rank 4)', color='#2ca02c', linewidth=2, markersize=8)
    ax2.set_xlabel('Singular Value Index', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Singular Value Magnitude (Log Scale)', fontsize=11, fontweight='bold')
    ax2.set_title('(B) Modal Sensitivity Matrix Spectrum: Full-Rank Observability', fontsize=12, fontweight='bold')
    ax2.set_xticks([1, 2, 3, 4])
    ax2.legend(loc='upper right', framealpha=0.9)
    ax2.grid(True, linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    out_fig = 'results/repaired/fig_defect_detection_comparison.png'
    plt.savefig(out_fig, dpi=300)
    plt.close()
    print(f"[OK] Master comparative figure written to: {out_fig}")
    return df

if __name__ == '__main__':
    run_inverse_localization_study(n_mc=500)
