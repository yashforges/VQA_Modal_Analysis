"""
Multi-mode structural defect sensitivity experiment across Mode 1 and Mode 2.
Evaluates multi-scenario structural damage localization across Mode 1 (Even) and Mode 2 (Odd)
using the actual RepairedVQGESolver.
Demonstrates the fundamental mechanics principle:
- Mid-Span damage is primarily sensitive to Mode 1 (maximum bending moment at center).
- Near-Support damage is primarily sensitive to Mode 2 (maximum rotational shear / slope at ends).
Outputs:
results/repaired/defect_detection_results.csv
"""
import sys
import os
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.fea import assemble_beam, apply_simply_supported_bc, classical_modal_analysis, beam_element_stiffness, beam_element_mass
from src.solver_repaired import RepairedVQGESolver

def assemble_damaged_beam(n_elem, damage_vec, E=200e9, I=8.33e-6, rho=7850.0, A=0.01, L=1.0):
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
    Kd_red = K_d[np.ix_(free_dofs, free_dofs)]
    Md_red = M_d[np.ix_(free_dofs, free_dofs)]
    return Kd_red, Md_red

def run_defect_detection_study():
    print(" MULTI-MODE DEFECT DETECTION STUDY")
    
    n_elem = 4 # 4 elements -> 8 DOFs -> 3 qubits
    n_qubits = 3
    
    # Intact baseline
    K_intact, M_intact = assemble_damaged_beam(n_elem, [0.0, 0.0, 0.0, 0.0])
    w_intact_cl, _ = classical_modal_analysis(K_intact, M_intact)
    w1_0 = float(w_intact_cl[0])
    w2_0 = float(w_intact_cl[1])
    
    # Scenarios: Near-Support (Elem 0), Mid-Span (Elem 1), Dual Crack (Elem 0 & 1)
    severities = [0.05, 0.10, 0.20, 0.30]
    scenarios = []
    for s in severities:
        scenarios.append(('Near_Support', s, [s, 0.0, 0.0, 0.0]))
    for s in severities:
        scenarios.append(('Mid_Span', s, [0.0, s, 0.0, 0.0]))
    for s in severities:
        scenarios.append(('Dual_Crack', s, [s, s, 0.0, 0.0]))
        
    records = []
    os.makedirs('results/repaired', exist_ok=True)
    
    print(f"Intact Frequencies: Mode 1 = {w1_0:.2f} rad/s | Mode 2 = {w2_0:.2f} rad/s\n")
    
    for sc_type, sev, d_vec in scenarios:
        Kd_red, Md_red = assemble_damaged_beam(n_elem, d_vec)
        w_cl, _ = classical_modal_analysis(Kd_red, Md_red)
        w1_true = float(w_cl[0])
        w2_true = float(w_cl[1])
        
        # 1. Mode 1 VQGE
        solver1 = RepairedVQGESolver(Kd_red, Md_red, n_qubits, reps=2, mode_parity=1)
        res1 = solver1.solve(method='L-BFGS-B')
        w1_vqge = res1['omega']
        
        # 2. Mode 2 VQGE
        solver2 = RepairedVQGESolver(Kd_red, Md_red, n_qubits, reps=2, mode_parity=-1)
        res2 = solver2.solve(method='L-BFGS-B')
        w2_vqge = res2['omega']
        
        # Frequency drops
        dw1_true = w1_0 - w1_true
        dw1_vqge = w1_0 - w1_vqge
        dw1_pct = dw1_true / w1_0 * 100.0
        
        dw2_true = w2_0 - w2_true
        dw2_vqge = w2_0 - w2_vqge
        dw2_pct = dw2_true / w2_0 * 100.0
        
        print(f"[{sc_type:<12} {sev*100:2.0f}%] Mode 1: Drop = {dw1_vqge:6.2f} rad/s ({dw1_pct:4.1f}%) | Mode 2: Drop = {dw2_vqge:6.2f} rad/s ({dw2_pct:4.1f}%)")
        
        records.append({
            'scenario': sc_type,
            'severity_pct': sev * 100.0,
            'mode1_intact_freq': w1_0,
            'mode1_true_damaged': w1_true,
            'mode1_vqge_damaged': w1_vqge,
            'mode1_freq_drop_rad_s': dw1_vqge,
            'mode1_shift_pct': dw1_pct,
            'mode2_intact_freq': w2_0,
            'mode2_true_damaged': w2_true,
            'mode2_vqge_damaged': w2_vqge,
            'mode2_freq_drop_rad_s': dw2_vqge,
            'mode2_shift_pct': dw2_pct,
            'primary_detectable_mode': 'Mode 1' if dw1_pct > dw2_pct else 'Mode 2'
        })
        
    df = pd.DataFrame(records)
    out_csv = 'results/repaired/defect_detection_results.csv'
    df.to_csv(out_csv, index=False)
    print(f"\n[OK] Defect detection results saved to {out_csv}")
    return df

if __name__ == '__main__':
    run_defect_detection_study()
