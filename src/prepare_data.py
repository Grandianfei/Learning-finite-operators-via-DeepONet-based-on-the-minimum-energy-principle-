"""Prepare standardized NPZ datasets from COMSOL-MATLAB raw archives.

Applies symmetric Dirichlet elimination to the exported finite element systems
(K, L) -> (A, b), verifies strict positive definiteness and COMSOL reference
consistency, and preserves the exact train/test splits for Cases I, II, III,
and the 373-node quadratic (P2) single-instance Case I experiment.
"""

from __future__ import annotations

import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.spatial import cKDTree

from fem_solver import REACTION, boundary_nodes, evaluate_gaussian, gaussian_parameters

SHAPES = {1: "Square", 3: "Cross", 4: "Trapezoid", 5: "Pentagon"}


def sha256_file(path: Path) -> str:
    """Compute the SHA-256 checksum of a file for provenance verification."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _ensure_real(values: np.ndarray) -> np.ndarray:
    if np.any(np.imag(values) != 0):
        raise ValueError("Expected strictly real arrays for the SPD scalar model.")
    return np.asarray(np.real(values))


def subdivide_p2_elements(coords: np.ndarray, elements: np.ndarray) -> np.ndarray:
    """Split each 6-node P2 triangle into four sub-triangles for visualization/boundary checks."""
    triangles = []
    for elem in elements:
        nodes = coords[elem]
        for vertices in combinations(range(6), 3):
            mids = sorted(set(range(6)) - set(vertices))
            a, b, c = vertices
            expected_mids = (nodes[[a, b, c]] + nodes[[b, c, a]]) / 2.0
            dist = np.linalg.norm(expected_mids[:, None, :] - nodes[mids], axis=-1)
            match = dist.argmin(axis=1)
            if len(set(match)) == 3 and dist[np.arange(3), match].max() < 1e-10:
                ab, bc, ca = [mids[k] for k in match]
                triangles.extend(
                    elem[face] for face in ([a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca])
                )
                break
        else:
            raise ValueError("Unable to identify vertex and midpoint nodes in P2 element.")
    return np.asarray(triangles, dtype=np.int64)


def convert_raw_archive(
    raw_path: Path,
    output_path: Path,
    split_path: Path | None = None,
    processed_path: Path | None = None,
    *,
    total_boundary: float = 0.0,
    parameters: np.ndarray | None = None,
) -> None:
    """Convert one COMSOL-MATLAB .mat export into a Dirichlet-eliminated .npz archive."""
    raw = loadmat(raw_path, variable_names=["Matrix", "Ebz_all"])
    cells = raw["Matrix"]
    inputs = _ensure_real(raw["Ebz_all"][..., 0])
    outside = ~np.isfinite(inputs[0])
    if not np.all(~np.isfinite(inputs) == outside) or np.any(np.isinf(inputs)):
        raise ValueError(f"Inconsistent domain mask in {raw_path}")
    images = np.nan_to_num(inputs, nan=0.0).astype(np.float32)

    coords = np.asarray(cells[5, 0], dtype=np.float64)
    elements = cells[6, 0].astype(np.int64) - 1
    triangles = subdivide_p2_elements(coords, elements) if elements.shape[1] == 6 else elements
    bd = boundary_nodes(triangles)

    rows, cols, values = (np.ravel(cells[k, 0]) for k in range(3))
    physical_xy = (coords + 1.0) / 2.0
    matrix = np.zeros((len(coords), len(coords)), dtype=np.float64)
    matrix[rows - 1, cols - 1] = _ensure_real(values)
    if np.max(np.abs(matrix - matrix.T)) > 1e-12 or np.linalg.eigvalsh(matrix)[0] <= 0.0:
        raise ValueError(f"Exported stiffness matrix is not real SPD in {raw_path}")

    rhs = _ensure_real(np.stack([v.ravel() for v in cells[3]]))
    labels = _ensure_real(np.stack([v.ravel() for v in cells[4]]))
    params = (
        gaussian_parameters()
        if parameters is None
        else np.asarray(parameters, dtype=np.float64).reshape(-1, 3)
    )
    if len(params) != len(labels):
        raise ValueError(f"Parameter count mismatch in {raw_path}")

    g_nodes, _, lap_nodes = evaluate_gaussian(params, physical_xy)

    # Symmetric Dirichlet elimination: u|_dOmega = total_boundary - g.
    bd_values = total_boundary - g_nodes[:, bd]
    rhs_pec = rhs - bd_values @ matrix[:, bd].T
    rhs_pec[:, bd] = bd_values
    matrix_pec = matrix.copy()
    matrix_pec[bd, :] = 0.0
    matrix_pec[:, bd] = 0.0
    matrix_pec[bd, bd] = 1.0

    residual_max = float(np.max(np.abs(labels @ matrix_pec - rhs_pec)))
    if residual_max > 2e-6:
        raise ValueError(f"Dirichlet-eliminated residual too large ({residual_max:.2e}) in {raw_path}")

    arrays = dict(
        coords=coords,
        triangles=triangles,
        boundary=bd,
        image=images,
        matrix=matrix,
        rhs=rhs,
        labels=labels,
        parameters=params,
        matrix_pec=matrix_pec,
        rhs_pec=rhs_pec,
        g_nodes=g_nodes,
        strong_rhs=lap_nodes / REACTION - g_nodes,
        total_boundary=total_boundary,
    )
    meta = dict(
        source=raw_path.name,
        source_sha256=sha256_file(raw_path),
        samples=len(labels),
        dofs=len(coords),
        free_dofs=len(coords) - len(bd),
        element_order=2 if elements.shape[1] == 6 else 1,
        total_boundary=total_boundary,
        min_eigenvalue_spd=float(np.linalg.eigvalsh(matrix_pec)[0]),
        max_reference_residual=residual_max,
    )

    if split_path is not None:
        saved = loadmat(split_path)
        train_idx = saved["trainIdx"].ravel().astype(np.int64) - 1
        test_idx = saved["testIdx"].ravel().astype(np.int64) - 1
        if processed_path is not None:
            proc = loadmat(processed_path)
            for name, ids in (("train", train_idx), ("test", test_idx)):
                np.testing.assert_allclose(labels[ids], proc[f"Ez_{name}"])
        arrays.update(train=train_idx, test=test_idx)
        meta.update(train=len(train_idx), test=len(test_idx))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output_path, **arrays)
    output_path.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {output_path}: {meta['dofs']} DoFs ({meta['free_dofs']} free), "
          f"min eig={meta['min_eigenvalue_spd']:.4f}, max res={residual_max:.2e}")


def match_case3_split(merged_mat_path: Path, data_dir: Path) -> None:
    """Recover the exact Case III 2,710/678 train/test geometry-sample split."""
    keys = ["coord_len", "X", "b", "Ez", "Epsilon"]
    parts = ("train", "test")
    archive = loadmat(merged_mat_path, variable_names=[f"{k}_{p}" for p in parts for k in keys])
    result = {p: np.zeros((len(archive[f"X_{p}"]), 2), dtype=np.int64) for p in parts}
    counts = {}

    for shape_id, name in SHAPES.items():
        fname = "case3_square" if shape_id == 1 else f"shape{shape_id}"
        with np.load(data_dir / f"{fname}.npz") as data:
            coords, rhs, fields, images = (data[k] for k in ("coords", "rhs", "labels", "image"))
        n_nodes = len(coords)
        tree = cKDTree(rhs)
        used = np.zeros(len(rhs), dtype=bool)
        counts[name] = {}
        for part in parts:
            rows = np.flatnonzero(archive[f"coord_len_{part}"].ravel() == n_nodes)
            saved_rhs = archive[f"b_{part}"][rows, :n_nodes]
            dists, candidates = tree.query(saved_rhs, k=12)
            for ordinal, row in enumerate(rows):
                img = np.nan_to_num(archive[f"Epsilon_{part}"][row, 0], nan=0.0).astype(np.float32)
                fld = archive[f"Ez_{part}"][row, :n_nodes]
                for j in sorted(candidates[ordinal][dists[ordinal] < 1e-8]):
                    if (
                        not used[j]
                        and np.allclose(rhs[j], saved_rhs[ordinal], rtol=1e-10, atol=1e-10)
                        and np.allclose(fields[j], fld, rtol=1e-10, atol=1e-10)
                        and np.allclose(images[j], img, rtol=1e-7, atol=1e-8)
                    ):
                        result[part][row] = (shape_id, j)
                        used[j] = True
                        break
                else:
                    raise ValueError(f"Failed to match Case III {part}[{row}] for {name}")
            counts[name][part] = len(rows)
        if not used.all():
            raise ValueError(f"Unmatched samples remaining for {name}")

    out_path = data_dir / "case3_split.npz"
    np.savez(out_path, **result)
    summary = dict(counts=counts, train=len(result["train"]), test=len(result["test"]))
    out_path.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {out_path}: {summary}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite",
        choices=("case1", "case2", "case3", "single"),
        required=True,
        help="Benchmark suite to prepare.",
    )
    parser.add_argument("--raw-dir", type=Path, required=True, help="Directory with COMSOL .mat exports.")
    parser.add_argument("--out-dir", type=Path, default=Path("data"), help="Output directory for .npz files.")
    parser.add_argument(
        "--case3-merged-mat",
        type=Path,
        default=None,
        help="Optional merged Case III split archive (deepOnet_data_C1_3388.mat).",
    )
    args = parser.parse_args()

    if args.suite == "case1":
        convert_raw_archive(
            args.raw_dir / "Train_data_A1_847.mat",
            args.out_dir / "shape1.npz",
            args.raw_dir / "idx_A1_847.mat",
            args.raw_dir / "deepOnet_data_A1_847.mat",
            total_boundary=0.0,
        )
    elif args.suite == "case2":
        convert_raw_archive(
            args.raw_dir / "Train_data_A1_847.mat",
            args.out_dir / "case2" / "shape1.npz",
            args.raw_dir / "idx_A1_847.mat",
            args.raw_dir / "deepOnet_data_A1_847.mat",
            total_boundary=1.0,
        )
    elif args.suite == "case3":
        convert_raw_archive(args.raw_dir / "Train_data_A1_847.mat", args.out_dir / "case3_square.npz")
        for shape_id in (3, 4, 5):
            convert_raw_archive(
                args.raw_dir / f"Train_data_A{shape_id}_847.mat",
                args.out_dir / f"shape{shape_id}.npz",
            )
        if args.case3_merged_mat is not None:
            match_case3_split(args.case3_merged_mat, args.out_dir)
    elif args.suite == "single":
        convert_raw_archive(
            args.raw_dir / "Train_data_A1_1.mat",
            args.out_dir / "single" / "shape1.npz",
            args.raw_dir / "idx_A1_1.mat",
            args.raw_dir / "deepOnet_data_A1_1.mat",
            total_boundary=0.0,
            parameters=np.array([[0.25, 0.15, 0.0]]),
        )


if __name__ == "__main__":
    main()
