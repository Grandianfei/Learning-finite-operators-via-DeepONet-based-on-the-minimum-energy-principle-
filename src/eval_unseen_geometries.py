"""Zero-shot evaluation of the trained Case III operator on five unseen geometries.

Reproduces Section 4.2.3, Fig. 5, and Supplementary Table S1:
  - Rounded square (corner radius 0.15 m)
  - Disk (center (0.5, 0.5) m, radius 0.50 m)
  - Rotated ellipse (semi-axes 0.48 m and 0.35 m, rotated 25 deg)
  - Regular hexagon (circumradius 0.50 m)
  - Chamfered square (0.12 m corner chamfer)

Each geometry is meshed independently and solved with the sparse P1 FEM solver
across all 847 elliptical Gaussian excitations without retraining the operator.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import splu
from scipy.spatial import Delaunay
import torch

from evaluate_and_plot import compute_field_metrics
from fem_solver import LinearTriangleFEM, evaluate_gaussian, gaussian_parameters
from models import build_deeponet
from train_case1 import compute_nodal_metrics, evaluate_model, summarize_scores


def unseen_geometry_definitions():
    """Return exact polygon vertex definitions for the five unseen test domains."""
    r = 0.15
    centers = [(1 - r, 1 - r), (r, 1 - r), (r, r), (1 - r, r)]
    rounded = [
        np.asarray(c) + r * np.column_stack((np.cos((k + np.linspace(0, 1, 13)) * np.pi / 2),
                                             np.sin((k + np.linspace(0, 1, 13)) * np.pi / 2)))
        for k, c in enumerate(centers)
    ]
    theta = np.arange(96) * (2.0 * np.pi / 96.0)
    circle = np.column_stack((np.cos(theta), np.sin(theta)))
    angle = np.deg2rad(25.0)
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    hex_theta = np.arange(6) * (np.pi / 3.0)
    d, q = 0.12, 0.88
    return (
        ("rounded_square", "Rounded square", np.concatenate(rounded), "Corner radius 0.15 m"),
        ("disk", "Disk", 0.5 + 0.5 * circle, "Radius 0.50 m"),
        ("ellipse", "Ellipse", 0.5 + (circle * [0.48, 0.35]) @ rot.T, "Semi-axes 0.48 & 0.35 m, rotated 25 deg"),
        ("hexagon", "Regular hexagon", 0.5 + 0.5 * np.column_stack((np.cos(hex_theta), np.sin(hex_theta))),
         "Circumradius 0.50 m"),
        ("octagon", "Chamfered square",
         np.array([[d, 0], [q, 0], [1, d], [1, q], [q, 1], [d, 1], [0, q], [0, d]], dtype=np.float64),
         "Chamfer 0.12 m at each corner"),
    )


def points_inside_convex_polygon(points: np.ndarray, vertices: np.ndarray, clearance: float = 0.0):
    sides = np.roll(vertices, -1, axis=0) - vertices
    normals = np.column_stack((-sides[:, 1], sides[:, 0])) / np.linalg.norm(sides, axis=1)[:, None]
    offsets = (normals * vertices).sum(axis=1)
    return ((points @ normals.T - offsets) >= clearance - 2e-12).all(axis=-1)


def mesh_convex_polygon(vertices: np.ndarray, spacing: float = 0.058):
    """Build a uniform P1 Delaunay triangulation for a convex polygon inside [0, 1]^2."""
    boundary_pts = []
    for p, q in zip(vertices, np.roll(vertices, -1, axis=0)):
        n_seg = int(np.ceil(np.linalg.norm(q - p) / spacing))
        boundary_pts.append(np.linspace(p, q, n_seg, endpoint=False))
    boundary = np.concatenate(boundary_pts)

    rows = []
    dy = np.sqrt(3.0) * spacing / 2.0
    for idx, y in enumerate(np.arange(dy, 1.0, dy)):
        x = np.arange(spacing * (0.5 + 0.5 * (idx % 2)), 1.0, spacing)
        rows.append(np.column_stack((x, np.full_like(x, y))))
    interior = np.concatenate(rows)
    interior = interior[points_inside_convex_polygon(interior, vertices, clearance=0.36 * spacing)]
    coords = np.concatenate((boundary, interior))

    triangles = Delaunay(coords).simplices
    twice_area = np.abs(np.linalg.det(coords[triangles[:, 1:]] - coords[triangles[:, :1]]))
    triangles = triangles[twice_area > 1e-11]
    used, remapped = np.unique(triangles, return_inverse=True)
    return coords[used], remapped.reshape(-1, 3)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Trained Case III energy checkpoint.pt.")
    parser.add_argument("--out", type=Path, default=Path("outputs/unseen_geometries"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = build_deeponet(seed=ckpt.get("seed", 123), device=device, dtype=torch.float32)
    model.load_state_dict(ckpt["model"])
    model.eval()

    params = gaussian_parameters()
    sample_ids = np.arange(len(params))
    axis = np.linspace(0.0, 1.0, 128)
    xy_grid = np.stack(np.meshgrid(axis, axis[::-1]), axis=-1)

    summary_rows = []
    for key, name, vertices, desc in unseen_geometry_definitions():
        coords, triangles = mesh_convex_polygon(vertices)
        mask = points_inside_convex_polygon(xy_grid, vertices)
        images = np.empty((len(sample_ids), *mask.shape), dtype=np.float32)
        for chunk in np.array_split(sample_ids, 32):
            images[chunk] = evaluate_gaussian(params[chunk], xy_grid)[0] * mask

        pred = evaluate_model(
            model, dict(coords=2.0 * coords - 1.0, image=images), sample_ids, 32, device, torch.float32
        )

        fem = LinearTriangleFEM(coords, triangles, quadrature=5)
        factor = splu(fem.matrix)
        refs = []
        for p in params:
            rhs, trace = fem.assemble_load(p)
            refs.append(fem.restore(factor.solve(rhs), trace))
        reference = np.stack(refs)

        metrics = compute_nodal_metrics(pred, reference)
        stats = summarize_scores(metrics)
        spatial = compute_field_metrics(pred, reference, 2.0 * coords - 1.0, triangles, order=1)
        rel_l2_spatial_mean = float(np.mean(spatial["rel_spatial_l2_pct"]))
        rel_l2_spatial_p95 = float(np.percentile(spatial["rel_spatial_l2_pct"], 95))
        summary_rows.append(
            dict(
                geometry=key,
                name=name,
                description=desc,
                dofs=len(coords),
                free_dofs=len(fem.interior),
                test_samples=len(sample_ids),
                mse_mean=stats["mse"]["mean"],
                mse_p95=stats["mse"]["p95"],
                spatial_rel_l2_mean_pct=rel_l2_spatial_mean,
                spatial_rel_l2_p95_pct=rel_l2_spatial_p95,
            )
        )
        np.savez_compressed(
            args.out / f"{key}.npz",
            coords=2.0 * coords - 1.0,
            triangles=triangles,
            sample_id=sample_ids + 1,
            parameters=params,
            prediction=pred,
            reference=reference,
            boundary=fem.boundary,
            **metrics,
        )
        print(f"{name:18s} | DoFs={len(coords):3d}/{len(fem.interior):3d} | "
              f"MSE={stats['mse']['mean']:.2e} | spatial_rel_L2={rel_l2_spatial_mean:.3f}% "
              f"(P95={rel_l2_spatial_p95:.3f}%)")

    with (args.out / "geometry_scores.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)
    (args.out / "summary.json").write_text(json.dumps(summary_rows, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
