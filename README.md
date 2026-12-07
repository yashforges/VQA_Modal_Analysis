# Physics-Informed Variational Quantum Eigensolver for Structural Modal Analysis and Defect Sensitivity

Official Python implementation, finite element benchmark matrices, and reproducibility scripts accompanying the research manuscript:

> **Physics-Informed Variational Quantum Eigensolver for Structural Modal Analysis and Defect Sensitivity**  
> Soumit Das, Yash Salke, Nahush Kale, Advait Chaudhari, Mukta Nivelkar, and Sunil Bhirud

---

## Overview

Discretising linear structural elastodynamics via the Finite Element Method (FEM) yields the generalised eigenvalue problem $K \varphi = \omega^2 M \varphi$. Transforming this pencil into standard Hermitian form $H = M^{-1/2} K M^{-1/2}$ destroys banded matrix sparsity and inflates Pauli operator multiplicity.

This repository implements a **Variational Quantum Generalized Eigensolver (VQGE)** tailored for structural continuum mechanics:
1. **Generalised Rayleigh Quotient Co-Sampling:** Direct expectation co-sampling over sparse Gershgorin-normalised stiffness ($K_s$) and consistent mass ($M_s$) operators without dense $M^{-1/2}$ factorisation.
2. **Mechanics Reflection Parity Tapering ($T_{\mathrm{mech}}, V_{\mathrm{mech}}$):** Mixed-parity discrete reflection operator (even transverse deflection parity, odd rotational slope parity) commuting exactly with Hermite-cubic Euler–Bernoulli pencils ($[K, T_{\mathrm{mech}}] = [M, T_{\mathrm{mech}}] = 0$), enabling 1-qubit parity tapering and cross-sector deflation-free extraction of Modes 1–4.
3. **Finite-Shot Variance & Conditioning Analysis:** Exact untruncated Pauli scaling ($q = 2\dots 6$ qubits), diagonal congruence equilibration, classical Guyan static condensation trade-off benchmarks, and $L_1$ / Neyman shot allocation.
4. **Noisy Hardware Simulation & Error Mitigation:** Qiskit Aer depolarising/readout noise benchmarks and calibrated `FakeManilaV2` superconducting backend validation with Readout-Error Mitigation (REM) and Zero-Noise Extrapolation (ZNE).
5. **Forward-Model Defect Sensitivity & Inverse Localisation:** Single-setting parity-qubit asymmetry indicator ($\eta$) resolving spatial mirror-damage degeneracy in Tikhonov-regularised Non-Negative Least Squares (NNLS) localisation.

---

## Repository Structure

```text
VQA_Modal_Analysis/
├── src/
│   ├── fea.py                    # Hermite-cubic Euler-Bernoulli FEM assembly & boundary conditions
│   ├── quantum_setup.py          # Pauli decomposition & operator scaling utilities
│   ├── generalized_vqe.py        # Generalised Rayleigh quotient VQGE core routines
│   ├── symmetry_operator.py      # Mechanics reflection operator T_mech & eigenbasis V_mech
│   ├── symmetry_circuit.py       # In-circuit & tapered sector RealAmplitudes architectures
│   ├── solver_repaired.py        # Sector-aware multi-mode VQGE solver with intra-sector deflation
│   ├── ansatz.py                 # Hardware-Efficient Ansatz (HEA) baselines
│   ├── vqe_runner.py             # Multi-start L-BFGS-B and COBYLA optimisation driver
│   └── qpu_execution.py          # Calibrated FakeManilaV2 & Qiskit Aer error-mitigation runner
├── experiments/
│   ├── validate_fea.py           # Continuum vs. FEM modal convergence verification
│   ├── scaling_study.py          # Operator sparsity, Pauli expansion & gate-count scaling (q = 2..6)
│   ├── shot_budget_repaired.py   # Finite-shot Monte Carlo & analytical variance propagation
│   ├── verify_variance_reduction.py # Matched-shot variance comparison (standard H vs. Rayleigh)
│   ├── ansatz_ablation.py        # 50-start multi-architecture ansatz ablation
│   ├── optimizer_comparison.py   # L-BFGS-B vs. COBYLA convergence comparison
│   ├── noise_study.py            # Depolarising + readout noise & REM/ZNE benchmarks
│   ├── defect_detection_repaired.py # Element crack sensitivity & symmetry-breaking analysis
│   └── inverse_damage_localization.py # Weighted Tikhonov-NNLS localisation with parity observable η
├── tests/
│   ├── test_classical_fea_residuals.py
│   ├── test_generalized_eigenproblem.py
│   ├── test_symmetry_invariants.py
│   └── test_baseline_reproduction.py
├── results/
│   └── repaired/                 # Verified CSV/JSON benchmark outputs and summary plots
├── requirements.txt
└── LICENSE
```

---

## Installation & Reproducibility

### 1. Setup Environment
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux / macOS:
source venv/bin/activate

pip install -r requirements.txt
```

### 2. Run Unit & Symmetry Invariant Tests
```bash
python -m unittest tests/test_acceptance_suite.py
python tests/test_symmetry_invariants.py
```

### 3. Reproduce Manuscript Benchmarks
```bash
python experiments/validate_fea.py
python experiments/scaling_study.py
python experiments/verify_variance_reduction.py
python experiments/ansatz_ablation.py
python experiments/noise_study.py
python experiments/inverse_damage_localization.py
```

---

## License

Released under the [MIT License](LICENSE).
