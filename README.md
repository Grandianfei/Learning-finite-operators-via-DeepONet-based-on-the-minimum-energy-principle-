# Discrete Minimum-Energy DeepONet for Positive Definite Electromagnetics

Official reference implementation and pre-trained models for the paper:

> **Learning finite operators via DeepONet based on the minimum energy principle: A positive definite electromagnetics case**
> Fei Xing, Zhanpu Cui, and Xuejun Yu
> *Information and Electronics Division, China State Shipbuilding Corporation, 709 Research Institute, Wuhan 430000, Hubei, China*
> Submitted to *Neural Processing Letters*

---

## Overview

In the two-dimensional transverse-magnetic (TM) scalar negative-permittivity electromagnetic model ($\mu_r = 1$, $\varepsilon_r = -5$, $k_0 = 2\pi\ \mathrm{m}^{-1}$), finite element discretization produces a symmetric positive definite (SPD) linear system $\mathbf{A}\mathbf{u} = \mathbf{b}$. Rather than regressing against precomputed reference-field labels or evaluating second-order automatic-differentiation PDE residuals, the DeepONet is trained directly by minimizing the discrete Ritz energy functional

$$
J(\mathbf{u}_\theta) = \frac{1}{2}\mathbf{u}_\theta^{\mathsf{T}}\mathbf{A}\mathbf{u}_\theta - \mathbf{b}^{\mathsf{T}}\mathbf{u}_\theta
$$

using only the assembled stiffness matrix $\mathbf{A}$ and load vector $\mathbf{b}$ (after symmetric Dirichlet elimination). Precomputed COMSOL FEM solutions are used exclusively for evaluation and for the matched supervised DeepONet baseline.

### Key Highlights

- **Label-free variational training:** Reduces test mean nodal MSE by **63–92%** relative to matched supervised DeepONet across Cases I–III without reference-field labels (`Table 1`).
- **No higher-order autodiff:** Avoids the 1.7–1.8× second-order differentiation overhead of strong-form PINN-DeepONet while attaining **sub-0.14% relative spatial $L_2$ error** across Cases I–III and **41% lower MSE** than an unweighted FEONet-type residual in paired single-instance P2 fits (`Table 1`).
- **Zero-shot cross-geometry transfer:** Transfers without retraining to five genuinely unseen convex geometries—achieving **0.457–0.574%** mean relative spatial $L_2$ error on four near-symmetric domains and **2.117%** on a rotated ellipse (`Fig. 5`, `Table S1`).
- **Fast online inference:** Averages **1.59–2.77 ms/query** on one NVIDIA RTX 4090 GPU, yielding a **407–635×** mean online speedup over the paired single-core COMSOL 6.0 parametric workflow (`Table 2`, `Table S4`).

---

## Repository Structure

```text
.
├── README.md                          # Reproduction guide, quickstart, and paper-to-code mapping
├── LICENSE                            # MIT License
├── requirements.txt                   # Python dependencies
├── .gitignore                         # Ignores generated caches/raw archives; tracks pretrained weights & CSVs
├── pretrained_models/                 # Trained FP32 discrete-energy DeepONet checkpoints (~1.66 MB each)
│   ├── case1_energy.pt                # Case I baseline square (320 P1 nodes, E_z = 0)
│   ├── case2_energy.pt                # Case II non-homogeneous Dirichlet square (E_z = 1, Coons hard BC)
│   ├── case3_energy.pt                # Case III multi-geometry operator (Square, Cross, Trapezoid, Pentagon)
│   ├── case1_refined1_energy.pt       # Case I uniform refinement level 1 (1,217 P1 nodes)
│   └── case1_refined2_energy.pt       # Case I uniform refinement level 2 (4,745 P1 nodes)
├── results/                           # Curated benchmark summary tables matching the manuscript & SI
│   ├── table1_loss_comparison.csv     # Table 1: Controlled four-objective & single-instance P2 comparisons
│   ├── table2_online_latency.csv      # Table 2: Paired COMSOL 6.0 vs. DeepONet online latency
│   ├── tableS1_unseen_geometries.csv  # Table S1: Zero-shot metrics across five unseen geometries
│   ├── tableS2_deduplicated_check.csv # Table S2: Symmetry-deduplicated test sensitivity check
│   ├── tableS3_mesh_refinement.csv    # Table S3: Case I nested mesh-refinement convergence
│   ├── tableS4a_offline_fem_timings.csv   # Table S4(a): Offline CPU sparse P1 FEM stage timings
│   └── tableS4b_online_query_breakdown.csv # Table S4(b): Paired online query stage breakdown
├── comsol_models/                     # COMSOL Multiphysics 6.0 models (.mph)
│   ├── ellipse_case1.mph              # Case I & Case III Square (320 P1 nodes, E_z = 0)
│   ├── ellipse_case2.mph              # Case II Non-homogeneous Dirichlet Square (320 P1 nodes, E_z = 1)
│   ├── ellipse_case3.mph              # Case III Cross (302 P1 nodes)
│   ├── ellipse_case4.mph              # Case III Trapezoid (240 P1 nodes)
│   └── ellipse_case5.mph              # Case III Pentagon (264 P1 nodes)
├── comsol_matlab/                     # COMSOL LiveLink for MATLAB dataset generators
│   ├── generate_comsol_dataset.m      # Parametric sweep over 847 elliptical Gaussians
│   ├── format_dataset.m               # Padded matrix formatting and train/test splits
│   ├── get_edges.m                    # Mesh edge extraction utility
│   └── run_all_cases.m                # End-to-end generator for Cases I, II, and III
├── comsol_java/
│   └── ComsolWorkflow.java            # Single-core COMSOL 6.0 online query benchmark harness
└── src/                               # PyTorch training, independent FEM, evaluation, and plotting code
    ├── __init__.py
    ├── models.py                      # 413,536-parameter Residual-CNN + Gated-MLP DeepONet
    ├── fem_solver.py                  # Independent sparse P1 FEM assembler & nested mesh refinement
    ├── prepare_data.py                # COMSOL .mat -> Dirichlet-eliminated SPD .npz converter
    ├── prepare_refined.py             # Nested uniform P1 refinements (320 -> 1,217 -> 4,745)
    ├── train_case1.py                 # Case I controlled 4-loss ablation, single-instance P2, & refined meshes
    ├── train_cases2_3.py              # Case II (Coons hard BC) & Case III (multi-shape) ablations
    ├── eval_unseen_geometries.py      # Zero-shot evaluation on 5 unseen convex geometries (no COMSOL needed)
    ├── benchmark_refinement.py        # Mesh-refinement accuracy & offline FEM stage timings
    ├── benchmark_comsol_workflow.py   # Paired COMSOL 6.0 vs. DeepONet (FP32/FP16) timings
    └── evaluate_and_plot.py           # Mass-matrix L2 metrics, symmetry deduplication, & figure plotting
```

---

## Installation

### Python Environment (Required for Inference, Training, Evaluation, and Plotting)

Tested with Python 3.10+ and PyTorch 2.5+ (CUDA recommended for training; CPU supported for evaluation and quickstart demo):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Optional COMSOL Environment (Only Required to Regenerate Raw `.mat` Exports or Rerun Table 2 COMSOL Timings)

- **COMSOL Multiphysics 6.0+** with RF/Wave Optics Module and **LiveLink for MATLAB** (`comsol_matlab/`).
- **`comsolcompile` / `comsol batch`** CLI tools (`comsol_java/ComsolWorkflow.java`).

---

## Quickstart: Zero-Shot Unseen-Geometry Evaluation (No COMSOL Required)

Using the included pre-trained Case III checkpoint (`pretrained_models/case3_energy.pt`) and the built-in sparse P1 FEM reference solver (`src/fem_solver.py`), you can immediately reproduce **Fig. 5** and **Supplementary Table S1** across all five unseen geometries (847 excitations each) without COMSOL:

```bash
export PYTHONPATH=src   # Windows PowerShell: $env:PYTHONPATH = "src"

python src/eval_unseen_geometries.py \
    --checkpoint pretrained_models/case3_energy.pt \
    --out outputs/unseen_geometries \
    --device cpu        # Use --device cuda if a GPU is available

python src/evaluate_and_plot.py plot-unseen \
    --unseen-dir outputs/unseen_geometries \
    --out outputs/fig5_unseen_geometries.pdf
```

---

## Full End-to-End Reproduction Guide

### Step 1: Generate Raw COMSOL Datasets (Optional if Using Archived `.mat` Exports)

From `comsol_matlab/` with COMSOL LiveLink for MATLAB connected, run:

```matlab
run_all_cases
```

This sweeps the three-parameter elliptical Gaussian excitation family ($w_a, w_b \in [0.15, 0.25]\ \text{m}$ in $0.01\ \text{m}$ steps, $\alpha \in [0^\circ, 90^\circ]$ in $15^\circ$ steps; 847 configurations per geometry) and saves raw `.mat` archives under `raw_data/case{1,2,3}/`.

### Step 2: Prepare Standardized Dirichlet-Eliminated SPD Datasets

Convert COMSOL `.mat` exports into standardized `.npz` archives (applying symmetric Dirichlet elimination $\mathbf{u}|_{\partial\Omega} = E_{\text{bc}} - g$ and verifying strict positive definiteness):

```bash
export PYTHONPATH=src   # Windows PowerShell: $env:PYTHONPATH = "src"

python src/prepare_data.py --suite case1 --raw-dir raw_data/case1 --out-dir data
python src/prepare_data.py --suite case2 --raw-dir raw_data/case2 --out-dir data
python src/prepare_data.py --suite case3 --raw-dir raw_data/case3 --out-dir data \
    --case3-merged-mat raw_data/case3/deepOnet_data_C1_3388.mat
```

Generate the nested P1 uniform refinements for Case I (1,217 and 4,745 nodes; Supplementary Table S3):

```bash
python src/prepare_refined.py --data data/shape1.npz --out-dir data
```

### Step 3: Controlled Four-Objective Training (Table 1, Figs. 2–4, Figs. S1–S3)

Every controlled run shares the exact 413,536-parameter DeepONet (`src/models.py`), deterministic seed (`--seed 123`), batch size (`32`), optimizer (Adam, `lr=1e-3`, cosine annealing to `1e-7`, gradient-norm clipping `1.0`), and `1,000`-epoch budget.

**Case I (Unit square, homogeneous PEC boundary $E_z = 0$, 805 train / 42 test):**
```bash
for method in energy data pinn feonet; do
    python src/train_case1.py --method $method --data data --out runs/case1/$method
done
```

**Case II (Unit square, non-homogeneous Dirichlet boundary $E_z = 1$ via Coons-patch lifting, 805 train / 42 test):**
```bash
for method in energy data pinn feonet; do
    python src/train_cases2_3.py --case 2 --method $method --data data --out runs/case2/$method
done
```

**Case III (Four geometries: Square, Cross, Trapezoid, Pentagon; 2,710 train / 678 test):**
```bash
for method in energy data pinn feonet; do
    python src/train_cases2_3.py --case 3 --method $method --data data --out runs/case3/$method
done
```

**Paired single-instance Case I fits on the 373-node quadratic (P2) mesh (Table 1 bottom & Fig. S2):**
```bash
python src/prepare_data.py --suite single --raw-dir raw_data/case1 --out-dir data
for seed in 123 124 125; do
    for method in energy feonet; do
        python src/train_case1.py --method $method --seed $seed --data data/single --out runs/single/${method}_s${seed}
    done
done
```

**Refined Case I P1 meshes (Supplementary Table S3):**
```bash
python src/train_case1.py --method energy --data data/refined1 --out runs/refined1/energy
python src/train_case1.py --method energy --data data/refined2 --out runs/refined2/energy
```

### Step 4: Evaluation, Symmetry Deduplication, and Mesh-Refinement Benchmarks (Tables 1, S1–S3, S4a)

Evaluate any checkpoint (including `pretrained_models/*.pt`) for mass-matrix spatial $L_2$ error, normalized energy residual $R_E$, and symmetry-deduplicated test metrics (Table S2):

```bash
python src/evaluate_and_plot.py eval-checkpoint \
    --checkpoint pretrained_models/case1_energy.pt \
    --dataset data/shape1.npz \
    --out-json outputs/case1_eval.json

python src/evaluate_and_plot.py dedup-check \
    --dataset data/shape1.npz \
    --fields runs/case1/energy/fields.npz
```

Run the nested mesh-refinement convergence and offline CPU sparse FEM stage-timing benchmark (Tables S3 and S4a):

```bash
python src/benchmark_refinement.py \
    --data data/shape1.npz \
    --checkpoint-l0 pretrained_models/case1_energy.pt \
    --checkpoint-l1 pretrained_models/case1_refined1_energy.pt \
    --checkpoint-l2 pretrained_models/case1_refined2_energy.pt \
    --out outputs/refinement_benchmark
```

### Step 5: Paired COMSOL 6.0 vs. DeepONet Online Query Benchmark (Table 2 & Table S4b)

```bash
# 1. Generate paired query CSVs and shared 65x65 interior probe grids
python src/benchmark_comsol_workflow.py prepare \
    --data data --models-dir comsol_models --out outputs/comsol_benchmark

# 2. Compile ComsolWorkflow.java and execute via single-core COMSOL 6.0 batch mode
comsolcompile comsol_java/ComsolWorkflow.java
for group in case1 case2 case3_shape1 case3_shape3 case3_shape4 case3_shape5; do
    (cd outputs/comsol_benchmark/$group && comsol batch -np 1 -inputfile ../../../comsol_java/ComsolWorkflow.class)
done

# 3. Measure DeepONet FP32/FP16 online inference and summarize Table 2 / Table S4(b)
python src/benchmark_comsol_workflow.py measure --data data --runs runs --out outputs/comsol_benchmark
python src/benchmark_comsol_workflow.py summarize --data data --runs runs --out outputs/comsol_benchmark
```

---

## Paper-to-Code Mapping

| Paper Element | Description | Primary Script(s) & Saved Artifact(s) |
|---|---|---|
| **Fig. 1** | 413,536-param Residual-CNN + Gated-MLP DeepONet | `src/models.py` |
| **Figs. 2–4** | Cases I–III convergence ($R_E$ & test MSE), field maps, MSE distributions | `src/train_case1.py`, `src/train_cases2_3.py`, `pretrained_models/case{1,2,3}_energy.pt` |
| **Fig. 5 & Table S1** | Zero-shot transfer on five unseen geometries | `src/eval_unseen_geometries.py`, `src/evaluate_and_plot.py`, `results/tableS1_unseen_geometries.csv` |
| **Table 1 & Figs. S1–S3** | Controlled four-objective ablations & paired single-instance P2 fits | `src/train_case1.py`, `src/train_cases2_3.py`, `results/table1_loss_comparison.csv` |
| **Table S2** | Symmetry-deduplicated test-split sensitivity check | `src/evaluate_and_plot.py`, `results/tableS2_deduplicated_check.csv` |
| **Table S3 & Table S4(a)** | Nested P1 mesh refinement & offline FEM stage timings | `src/prepare_refined.py`, `src/benchmark_refinement.py`, `results/tableS3_mesh_refinement.csv`, `results/tableS4a_offline_fem_timings.csv` |
| **Table 2 & Table S4(b)** | Paired COMSOL 6.0 vs. DeepONet (FP32/FP16) online query timings | `comsol_java/ComsolWorkflow.java`, `src/benchmark_comsol_workflow.py`, `results/table2_online_latency.csv`, `results/tableS4b_online_query_breakdown.csv` |

---

## Architecture & Hyperparameter Summary

- **Branch network (305,056 parameters):** Input $(g, \tilde{x}, \tilde{y}) \in \mathbb{R}^{3 \times 128 \times 128}$ $\to$ two $3\times 3$ Conv2d (`32` ch, `InstanceNorm2d`, ReLU) $\to$ stride-2 ResidualBlock (`32 -> 64`) $\to$ stride-2 ResidualBlock (`64 -> 128`) $\to$ global average pooling $\to$ Linear(`128 -> 64`).
- **Trunk network (108,480 parameters):** Normalized coordinates $(\xi, \eta) \in [-1, 1]^2$ $\to$ dual Tanh encoders $U, V$ (width `128`) + 6 gated hidden layers $H \leftarrow (1 - Z) \odot U + Z \odot V$ $\to$ Linear(`128 -> 64`).
- **Total trainable parameters:** `413,536`.
- **Optimization:** Adam (`lr=1e-3`), cosine annealing (`eta_min=1e-7`), gradient-norm clipping `1.0`, batch size `32`, `1,000` epochs, FP32 training.

---

## Citation

If you find this repository useful in your research, please cite:

```bibtex
@article{xing2026deeponet_energy,
  title   = {Learning finite operators via {DeepONet} based on the minimum energy principle: A positive definite electromagnetics case},
  author  = {Xing, Fei and Cui, Zhanpu and Yu, Xuejun},
  journal = {Neural Processing Letters},
  year    = {2026}
}
```

## License

This project is released under the [MIT License](LICENSE).
