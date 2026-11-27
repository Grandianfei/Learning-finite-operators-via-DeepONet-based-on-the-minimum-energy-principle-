"""Controlled four-objective training for Case II (non-homogeneous Dirichlet) and Case III (multi-shape).

Reproduces Table 1 (Cases II and III), Figs. 3-4, and Supplementary Figs. S1 and S3.
In Case II, all four training objectives share the exact hard-constrained trial
function:
    u_theta(g, x) = ell_g(x) + (1 - xi^2)(1 - eta^2) N_theta(g, x),
where ell_g is a Coons-patch boundary extension of the relative Dirichlet trace 1 - g.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch

from fem_solver import REACTION, evaluate_gaussian
from models import add_spatial_coord_channels, build_deeponet
from prepare_data import SHAPES
from train_case1 import (
    FEONET_RESIDUAL_FACTOR,
    add_common_args,
    compute_nodal_metrics,
    configure_runtime,
    discrete_fem_loss,
    load_shape_archives,
    make_batch_tensors,
    predict_nodal,
    run_training_loop,
    save_outputs,
    summarize_scores,
    trunk_with_laplacian,
)


def coons_square_lift(parameters: np.ndarray, xy: np.ndarray, total_boundary: float = 1.0):
    """Construct the Coons-patch boundary extension ell_g and its Laplacian on [0, 1]^2."""
    wa, wb, alpha = parameters.T
    c, s = np.cos(alpha), np.sin(alpha)
    diag = np.column_stack(((c / wa) ** 2 + (s / wb) ** 2, (s / wa) ** 2 + (c / wb) ** 2))
    lift = np.full((len(parameters), len(xy)), total_boundary, dtype=np.float64)
    lap = np.zeros_like(lift)
    blend = np.stack((1.0 - xy, xy))

    for normal in (0, 1):
        tangent = 1 - normal
        for side in (0, 1):
            bd_xy = xy.copy()
            bd_xy[:, normal] = side
            trace, grad, _ = evaluate_gaussian(parameters, bd_xy)
            second_tan = grad[..., tangent] ** 2 / trace - 2.0 * diag[:, tangent, None] * trace
            weight = blend[side, :, normal]
            lift -= weight * trace
            lap -= weight * second_tan

    for i, j in ((0, 0), (0, 1), (1, 0), (1, 1)):
        corner = evaluate_gaussian(parameters, np.asarray([[i, j]], dtype=np.float64))[0]
        lift += blend[i, :, 0] * blend[j, :, 1] * corner
    return lift, lap


def load_case_inputs(data_dir: Path, case_id: int):
    """Load meshes and train/test geometry-index splits for Case II or Case III."""
    if case_id == 2:
        groups = load_shape_archives(data_dir / "case2", [1])
        sq = groups[1]
        parts = {
            part: np.column_stack((np.ones(len(sq[part]), dtype=int), sq[part]))
            for part in ("train", "test")
        }
    else:
        groups = load_shape_archives(data_dir, list(SHAPES))
        with np.load(data_dir / "case3_split.npz") as split_file:
            parts = dict(split_file)
    return groups, parts


def group_indices_by_shape(pairs: np.ndarray, groups: dict):
    """Map archived (shape_id, sample_idx) pairs into geometry-contiguous arrays."""
    by_shape = {}
    order = np.empty(len(pairs), dtype=np.int64)
    offset = 0
    for shape_id in groups:
        mask = pairs[:, 0] == shape_id
        by_shape[shape_id] = pairs[mask, 1]
        order[mask] = offset + np.arange(mask.sum())
        offset += int(mask.sum())
    return by_shape, order


def merge_shape_metrics(per_shape: dict) -> dict[str, np.ndarray]:
    return {k: np.concatenate([v[k] for v in per_shape.values()]) for k in ("mse", "l2", "relative_l2")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.add_argument("--case", type=int, choices=(2, 3), required=True, help="Case ID (2 or 3).")
    args = parser.parse_args()

    device, dtype = configure_runtime(args)
    groups, parts = load_case_inputs(args.data, args.case)
    train_ids, sample_order_np = group_indices_by_shape(parts["train"], groups)
    test_ids, _ = group_indices_by_shape(parts["test"], groups)
    sample_order = torch.as_tensor(sample_order_np, device=device)

    images, group_idx, coords, matrix, rhs, labels, background, strong_rhs = make_batch_tensors(
        groups, train_ids, device, dtype
    )

    def to_tensor(arr):
        return torch.as_tensor(arr, device=device, dtype=dtype)

    node_counts = {s: len(g["coords"]) for s, g in groups.items()}
    valid_mask = np.arange(coords.shape[1])[None, :] < np.array(list(node_counts.values()))[:, None]
    bd_mask = np.zeros_like(valid_mask)
    for idx, shape_id in enumerate(groups):
        bd_mask[idx, groups[shape_id]["boundary"]] = True
    valid_t, bd_t, int_t = map(to_tensor, (valid_mask, bd_mask, valid_mask & ~bd_mask))

    lift_t = lift_lap_t = phi = grad_phi = lap_phi = all_lift = None
    if args.case == 2:
        sq = groups[1]
        all_lift, all_lap = coons_square_lift(sq["parameters"], (sq["coords"] + 1.0) / 2.0)
        lift_t = to_tensor(all_lift[train_ids[1]])
        lift_lap_t = to_tensor(all_lap[train_ids[1]])
        xi, eta = coords[0].T
        phi = ((1.0 - xi.square()) * (1.0 - eta.square()))[:, None]
        grad_phi = torch.stack((-2.0 * xi * (1.0 - eta.square()), -2.0 * eta * (1.0 - xi.square())))[..., None]
        lap_phi = (-2.0 * (2.0 - xi.square() - eta.square()))[:, None]

    model = build_deeponet(seed=args.seed, device=device, dtype=dtype)
    flat_coords = coords.reshape(-1, 2)

    def combine(coeffs, basis, sample_groups):
        if len(basis) == 1:
            return coeffs @ basis[0].T
        return torch.einsum("bd,bnd->bn", coeffs, basis[sample_groups])

    def objective(ids):
        sg = group_idx[ids]
        if args.method == "pinn":
            if lift_t is None:
                val, lap = trunk_with_laplacian(model.trunk_net, flat_coords)
            else:
                val, grad, lap = trunk_with_laplacian(model.trunk_net, flat_coords, with_gradient=True)
                lap = phi * lap + 2.0 * (grad_phi * grad).sum(dim=0) + lap_phi * val
                val = phi * val
            basis = val.reshape(*coords.shape[:2], -1)
        else:
            basis = model.trunk_net(coords)
            if lift_t is not None:
                basis = basis * phi

        coeffs = model.branch_net(
            add_spatial_coord_channels(images[ids]).contiguous(memory_format=torch.channels_last)
        )
        pred = combine(coeffs, basis, sg)
        if lift_t is not None:
            pred = pred + lift_t[ids]

        if args.method == "pinn":
            delta = 4.0 * combine(coeffs, lap.reshape_as(basis), sg)
            trace = pred + background[ids]
            if lift_t is not None:
                delta = delta + lift_lap_t[ids]
                trace = trace - 1.0
            res = pred - delta / REACTION - strong_rhs[ids]
            im, bm = int_t[sg], bd_t[sg]
            return (im * res.square()).sum() / im.sum() + (bm * trace.square()).sum() / bm.sum()
        if args.method == "data":
            m = valid_t[sg]
            return (m * (pred - labels[ids]).square()).sum() / m.sum()
        return discrete_fem_loss(args.method, pred, matrix, rhs[ids], sg)

    @torch.inference_mode()
    def evaluate(write_fields: bool = False):
        per_shape = {}
        for shape_id, mesh in groups.items():
            ids = test_ids[shape_id]
            xy_t = to_tensor(mesh["coords"])[None]
            imgs_t = to_tensor(mesh["image"][ids])[:, None]
            if lift_t is None:
                parts_out = [predict_nodal(model, b, xy_t, None) for b in imgs_t.split(args.batch_size)]
                pred_t = torch.cat(parts_out, dim=0)
            else:
                basis = model.trunk_net(xy_t)[0] * phi
                parts_out = [
                    model.branch_net(add_spatial_coord_channels(b).contiguous(memory_format=torch.channels_last))
                    @ basis.T
                    for b in imgs_t.split(args.batch_size)
                ]
                pred_t = torch.cat(parts_out, dim=0) + to_tensor(all_lift[ids])
            pred = pred_t.cpu().numpy()
            ref = mesh["labels"][ids]
            per_shape[shape_id] = compute_nodal_metrics(pred, ref)
            if write_fields:
                np.savez(
                    args.out / f"fields_shape{shape_id}.npz",
                    prediction=pred,
                    reference=ref,
                    coords=mesh["coords"],
                    triangles=mesh["triangles"],
                    boundary=mesh["boundary"],
                    parameters=mesh["parameters"][ids],
                    sample_id=ids + 1,
                    **per_shape[shape_id],
                )
        return per_shape

    config = dict(
        case=args.case,
        method=args.method,
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        eta_min=args.eta_min,
        grad_clip=1.0,
        train_samples=len(parts["train"]),
        test_samples=len(parts["test"]),
        nodes=node_counts,
        dirichlet_trace="1-g (hard)" if args.case == 2 else "-g (PEC)",
        update_steps=args.epochs * math.ceil(len(parts["train"]) / args.batch_size),
        precision=args.precision,
        device=str(device),
    )
    if args.method == "feonet":
        config["residual_factor"] = FEONET_RESIDUAL_FACTOR

    duration, history = run_training_loop(
        args, device, model, config, objective, lambda: merge_shape_metrics(evaluate()), sample_order
    )
    per_shape_scores = evaluate(write_fields=True)
    by_shape = {
        str(s): dict(samples=len(test_ids[s]), dofs=node_counts[s], scores=summarize_scores(val))
        for s, val in per_shape_scores.items()
    }
    save_outputs(args.out, config, duration, history, merge_shape_metrics(per_shape_scores), by_shape=by_shape)


if __name__ == "__main__":
    main()
