"""Generate nested P1 mesh-refinement datasets for Case I (Supplementary Table S3).

Starting from the baseline 320-node linear triangular mesh (``data/shape1.npz``),
performs two uniform bisections to produce 1,217-node (level 1) and 4,745-node
(level 2) Dirichlet-eliminated SPD systems sharing the exact 805/42 split.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import splu

from fem_solver import REACTION, LinearTriangleFEM, evaluate_gaussian, refine_mesh


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/shape1.npz"))
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    args = parser.parse_args()

    with np.load(args.data) as archive:
        base = dict(archive)

    coords = (base["coords"] + 1.0) / 2.0
    triangles = base["triangles"]
    parameters = base["parameters"]

    for level in (1, 2):
        coords, triangles = refine_mesh(coords, triangles)
        fem = LinearTriangleFEM(coords, triangles)
        lu = splu(fem.matrix, permc_spec="MMD_AT_PLUS_A")
        rhs_list, ref_list = [], []
        for params in parameters:
            b_int, bd_trace = fem.assemble_load(params)
            rhs_list.append(fem.restore(b_int, bd_trace))
            ref_list.append(fem.restore(lu.solve(b_int), bd_trace))

        matrix = fem.full.toarray()
        matrix[fem.boundary, :] = 0.0
        matrix[:, fem.boundary] = 0.0
        matrix[fem.boundary, fem.boundary] = 1.0
        labels = np.asarray(ref_list, dtype=np.float64)
        rhs = np.asarray(rhs_list, dtype=np.float64)
        np.testing.assert_allclose(
            labels[[0, 23, 432, 846]] @ matrix.T, rhs[[0, 23, 432, 846]], atol=1e-11
        )

        g, _, lap = evaluate_gaussian(parameters, coords)
        level_dir = args.out_dir / f"refined{level}"
        level_dir.mkdir(parents=True, exist_ok=True)
        np.savez(
            level_dir / "shape1.npz",
            coords=2.0 * coords - 1.0,
            triangles=triangles,
            boundary=fem.boundary,
            image=base["image"],
            matrix_pec=matrix,
            rhs_pec=rhs,
            labels=labels,
            parameters=parameters,
            strong_rhs=lap / REACTION - g,
            g_nodes=g,
            train=base["train"],
            test=base["test"],
        )
        print(
            f"Refinement level {level}: {len(coords)} total DoFs, "
            f"{len(fem.interior)} free DoFs -> {level_dir / 'shape1.npz'}"
        )


if __name__ == "__main__":
    main()
