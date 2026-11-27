"""Benchmark Case I mesh-refinement convergence and offline/online stage timings.

Reproduces Supplementary Tables S3 and S4(a):
  - Evaluates 320-, 1,217-, and 4,745-node P1 meshes and corresponding discrete-energy
    DeepONet models against an independent 18,737-node fine-mesh FEM reference
    on a shared 65x65 interior probe grid.
  - Reports single-core CPU sparse FEM fixed matrix assembly, sparse LU
    factorization, per-sample load assembly, and per-sample solve timings.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from time import perf_counter

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import numpy as np
from scipy.sparse.linalg import splu
import torch

from fem_solver import LinearTriangleFEM, build_interpolation_matrix, evaluate_gaussian, refine_mesh
from models import add_spatial_coord_channels, build_deeponet


def timed_call(fn, *args):
    t0 = perf_counter()
    res = fn(*args)
    return res, perf_counter() - t0


def build_probe_grid(n: int = 65) -> np.ndarray:
    axis = np.linspace(0.0, 1.0, n)
    gx, gy = np.meshgrid(axis, axis)
    return np.column_stack((gx.ravel(), gy.ravel()))


def load_energy_model(checkpoint_path: Path, device: torch.device):
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = build_deeponet(seed=ckpt.get("seed", 123), device=device, dtype=torch.float32)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt.get("training_seconds")


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/shape1.npz"))
    parser.add_argument("--checkpoint-l0", type=Path, required=True, help="320-node energy checkpoint.")
    parser.add_argument("--checkpoint-l1", type=Path, required=True, help="1,217-node energy checkpoint.")
    parser.add_argument("--checkpoint-l2", type=Path, required=True, help="4,745-node energy checkpoint.")
    parser.add_argument("--out", type=Path, default=Path("outputs/refinement_benchmark"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")

    with np.load(args.data) as archive:
        base = dict(archive)
    test_ids = base["test"]
    test_params = base["parameters"][test_ids]
    probes = build_probe_grid(65)

    # Construct 3 evaluated meshes (320, 1217, 4745) + fine reference (18737).
    coords, triangles = (base["coords"] + 1.0) / 2.0, base["triangles"]
    levels = [(coords, triangles)]
    for _ in range(3):
        coords, triangles = refine_mesh(coords, triangles)
        levels.append((coords, triangles))

    fine_xy, fine_tri = levels[-1]
    fine_fem, fine_mat_s = timed_call(LinearTriangleFEM, fine_xy, fine_tri, 5)
    fine_lu, fine_lu_s = timed_call(splu, fine_fem.matrix, "MMD_AT_PLUS_A")
    fine_proj = build_interpolation_matrix(fine_xy, fine_tri, probes)

    fine_fields, fine_rhs_t, fine_sol_t = [], [], []
    for p in test_params:
        (rhs, bd), t_rhs = timed_call(fine_fem.assemble_load, p)
        sol, t_sol = timed_call(fine_lu.solve, rhs)
        fine_rhs_t.append(t_rhs)
        fine_sol_t.append(t_sol)
        fine_fields.append(fine_proj @ fine_fem.restore(sol, bd))
    fine_fields = np.stack(fine_fields)
    fine_analytic_mse = float(np.mean((fine_fields + evaluate_gaussian(test_params, probes)[0]) ** 2))

    checkpoints = (args.checkpoint_l0, args.checkpoint_l1, args.checkpoint_l2)
    rows = []
    for level, ((xy, tri), ckpt_path) in enumerate(zip(levels[:-1], checkpoints)):
        fem, mat_s = timed_call(LinearTriangleFEM, xy, tri)
        lu, lu_s = timed_call(splu, fem.matrix, "MMD_AT_PLUS_A")
        proj = build_interpolation_matrix(xy, tri, probes)
        model, train_s = load_energy_model(ckpt_path, device)
        trunk_basis = model.trunk_net(torch.as_tensor(2.0 * xy - 1.0, device=device, dtype=torch.float32))

        fem_fine_mses, nn_fem_mses, nn_fine_mses, rhs_times, solve_times = [], [], [], [], []
        for k, (idx, p) in enumerate(zip(test_ids, test_params)):
            rhs_trials = [timed_call(fem.assemble_load, p) for _ in range(args.repeats)]
            rhs, bd = rhs_trials[-1][0]
            rhs_times.append(float(np.median([t for _, t in rhs_trials])))
            sol_trials = [timed_call(lu.solve, rhs) for _ in range(args.repeats)]
            sol = fem.restore(sol_trials[-1][0], bd)
            solve_times.append(float(np.median([t for _, t in sol_trials])))

            img = torch.as_tensor(base["image"][idx], device=device, dtype=torch.float32)[None, None]
            branch = model.branch_net(add_spatial_coord_channels(img).contiguous(memory_format=torch.channels_last))
            pred = (branch @ trunk_basis.T).cpu().numpy()[0].astype(np.float64)

            fem_fine_mses.append(float(np.mean((proj @ sol - fine_fields[k]) ** 2)))
            nn_fem_mses.append(float(np.mean((pred - sol) ** 2)))
            nn_fine_mses.append(float(np.mean((proj @ pred - fine_fields[k]) ** 2)))

        rows.append(
            dict(
                level=level,
                dofs=len(xy),
                free_dofs=len(fem.interior),
                fem_vs_fine_mse=float(np.mean(fem_fine_mses)),
                nn_vs_same_mesh_nodal_mse=float(np.mean(nn_fem_mses)),
                nn_vs_fine_mse=float(np.mean(nn_fine_mses)),
                fixed_matrix_assembly_ms=1e3 * mat_s,
                sparse_lu_factor_ms=1e3 * lu_s,
                per_sample_load_ms=1e3 * float(np.median(rhs_times)),
                per_sample_solve_ms=1e3 * float(np.median(solve_times)),
                deeponet_training_s=train_s,
            )
        )
        print(f"Level {level} ({len(xy)} DoFs): FEM_vs_fine={rows[-1]['fem_vs_fine_mse']:.2e}, "
              f"NN_vs_FEM={rows[-1]['nn_vs_same_mesh_nodal_mse']:.2e}, "
              f"NN_vs_fine={rows[-1]['nn_vs_fine_mse']:.2e}")

    with (args.out / "refinement_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    fine_meta = dict(
        fine_dofs=len(fine_xy),
        fine_free_dofs=len(fine_fem.interior),
        fine_vs_continuous_mse=fine_analytic_mse,
        fine_matrix_assembly_ms=1e3 * fine_mat_s,
        fine_lu_factor_ms=1e3 * fine_lu_s,
        fine_load_median_ms=1e3 * float(np.median(fine_rhs_t)),
        fine_solve_median_ms=1e3 * float(np.median(fine_sol_t)),
    )
    (args.out / "fine_reference.json").write_text(json.dumps(fine_meta, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
