"""Controlled loss ablation for Case I, single-instance P2 fits, and mesh refinements.

Reproduces:
  - Table 1 (Case I): Supervised DeepONet, strong-form PINN-DeepONet,
    unweighted FEONet-type residual (1/2 ||Au - b||_2^2), and Discrete energy
    (1/2 u^T A u - b^T u) under identical architecture, mesh, split, random
    seed, batch order, and 1,000-epoch Adam cosine-annealing budget.
  - Table 1 (Case I single) & Fig. S2: Paired single-instance runs on the
    373-node quadratic (P2) triangular mesh.
  - Supplementary Table S3: Discrete-energy training on refined P1 meshes
    (1,217 and 4,745 nodes).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from fem_solver import REACTION
from models import add_spatial_coord_channels, build_deeponet
from prepare_data import SHAPES

METHODS = ("energy", "data", "pinn", "feonet")
FEONET_RESIDUAL_FACTOR = 0.5


def load_shape_archives(data_dir: Path, shapes: list[int]) -> dict[int, dict[str, np.ndarray]]:
    """Load standardized NPZ archives for the requested geometry IDs."""
    names = ["case3_square" if s == 1 and len(shapes) > 1 else f"shape{s}" for s in shapes]
    return {s: dict(np.load(data_dir / f"{name}.npz")) for s, name in zip(shapes, names)}


def make_batch_tensors(groups, ids_by_shape, device: torch.device, dtype: torch.dtype):
    """Pack per-geometry coordinates, SPD systems, and excitation images into device tensors."""
    shapes = list(ids_by_shape)
    max_nodes = max(len(groups[s]["coords"]) for s in shapes)

    def to_tensor(arr):
        return torch.as_tensor(arr, device=device, dtype=dtype)

    def pad_nodes(arr, n_nodes):
        return np.pad(arr, ((0, 0), (0, max_nodes - n_nodes)))

    sizes = [len(groups[s]["coords"]) for s in shapes]
    ids_list = [ids_by_shape[s] for s in shapes]
    group_idx = to_tensor(np.repeat(np.arange(len(shapes)), [len(i) for i in ids_list])).long()
    coords = to_tensor(
        np.stack([np.pad(groups[s]["coords"], ((0, max_nodes - n), (0, 0))) for s, n in zip(shapes, sizes)])
    )
    matrices = to_tensor(
        np.stack(
            [
                np.pad(groups[s]["matrix_pec"], ((0, max_nodes - n), (0, max_nodes - n)))
                for s, n in zip(shapes, sizes)
            ]
        )
    )
    fields = [
        to_tensor(
            np.concatenate([pad_nodes(groups[s][key][idx], n) for s, idx, n in zip(shapes, ids_list, sizes)])
        )
        for key in ("rhs_pec", "labels", "g_nodes", "strong_rhs")
    ]
    images = to_tensor(
        np.concatenate([groups[s]["image"][idx] for s, idx in ids_by_shape.items()])
    ).unsqueeze(1)
    return images, group_idx, coords, matrices, *fields


def trunk_with_laplacian(trunk, coords: torch.Tensor, *, with_gradient: bool = False):
    """Analytically differentiate the gated Tanh trunk with respect to normalized coordinates."""

    def tanh_layer(linear, state=None):
        if state is None:
            z = linear(coords)
            grad = linear.weight.T[:, None, :].expand(-1, len(coords), -1)
            lap = torch.zeros_like(z)
        else:
            val, grad, lap = state
            z = linear(val)
            grad = F.linear(grad, linear.weight)
            lap = F.linear(lap, linear.weight)
        val = torch.tanh(z)
        slope = 1.0 - val.square()
        return val, slope * grad, slope * (lap - 2.0 * val * grad.square().sum(dim=0))

    u, ug, ul = tanh_layer(trunk.encodeU)
    v, vg, vl = tanh_layer(trunk.encodeV)
    diff, dg, dl = v - u, vg - ug, vl - ul
    state = tanh_layer(trunk.In)
    for layer in trunk.hidden_layers:
        z, zg, zl = tanh_layer(layer, state)
        state = (
            (1.0 - z) * u + z * v,
            ug + zg * diff + z * dg,
            ul + zl * diff + z * dl + 2.0 * (zg * dg).sum(dim=0),
        )
    val, grad, lap = state
    basis_vals = trunk.out(val)
    basis_lap = F.linear(lap, trunk.out.weight)
    if with_gradient:
        return basis_vals, F.linear(grad, trunk.out.weight), basis_lap
    return basis_vals, basis_lap


def predict_nodal(model, images: torch.Tensor, coords: torch.Tensor, group_idx: torch.Tensor | None):
    """Evaluate DeepONet nodal predictions for one or multiple geometries."""
    branch = model.branch_net(add_spatial_coord_channels(images).contiguous(memory_format=torch.channels_last))
    basis = model.trunk_net(coords)
    if len(coords) == 1:
        return branch @ basis[0].T
    return torch.einsum("bd,bnd->bn", branch, basis[group_idx])


def discrete_fem_loss(method: str, prediction: torch.Tensor, matrix: torch.Tensor, rhs: torch.Tensor, group_idx):
    """Compute either the discrete Ritz energy or the unweighted FEONet-type squared residual."""
    if len(matrix) == 1:
        applied = prediction @ matrix[0].T
    else:
        applied = torch.bmm(matrix[group_idx], prediction.unsqueeze(-1)).squeeze(-1)
    if method == "feonet":
        return FEONET_RESIDUAL_FACTOR * (applied - rhs).square().sum()
    return (prediction * (0.5 * applied - rhs)).sum()


def compute_nodal_metrics(prediction: np.ndarray, reference: np.ndarray) -> dict[str, np.ndarray]:
    """Compute per-sample nodal MSE, Euclidean l2 norm, and relative l2 norm."""
    error = prediction.astype(np.float64) - reference.astype(np.float64)
    abs_l2 = np.linalg.norm(error, axis=1)
    rel_l2 = abs_l2 / np.linalg.norm(reference.astype(np.float64), axis=1)
    return {"mse": (error**2).mean(axis=1), "l2": abs_l2, "relative_l2": rel_l2}


def summarize_scores(scores: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    """Aggregate mean, median, 95th percentile, and maximum across samples."""
    return {
        key: dict(
            mean=float(vals.mean()),
            median=float(np.median(vals)),
            p95=float(np.quantile(vals, 0.95)),
            max=float(vals.max()),
        )
        for key, vals in scores.items()
    }


@torch.inference_mode()
def evaluate_model(model, group: dict[str, np.ndarray], indices: np.ndarray, batch_size: int, device, dtype):
    """Predict nodal fields for the selected indices of a single geometry."""
    coords = torch.as_tensor(group["coords"], device=device, dtype=dtype)[None]
    images = torch.as_tensor(group["image"][indices], device=device, dtype=dtype)[:, None]
    chunks = [predict_nodal(model, img, coords, None) for img in images.split(batch_size)]
    return torch.cat(chunks, dim=0).cpu().numpy()


def configure_runtime(args) -> tuple[torch.device, torch.dtype]:
    """Configure deterministic PyTorch execution matching the manuscript protocol."""
    args.out.mkdir(parents=True, exist_ok=True)
    dtype = {"float32": torch.float32, "float64": torch.float64}[args.precision]
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    return device, dtype


def run_training_loop(args, device, model, config, objective_fn, diagnostic_fn=None, sample_order=None):
    """Fixed-budget Adam + cosine-annealing training loop shared across all objectives."""
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.eta_min)
    rng = torch.Generator().manual_seed(args.seed + 1)

    training_seconds = 0.0
    history = []
    n_train = config["train_samples"]

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    for epoch in range(1, args.epochs + 1):
        model.train()
        sync()
        t0 = perf_counter()
        perm = torch.randperm(n_train, generator=rng).to(device)
        if sample_order is not None:
            perm = sample_order[perm]
        batch_losses = []
        for batch_ids in perm.split(args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = objective_fn(batch_ids)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            batch_losses.append(loss.detach())
        scheduler.step()
        epoch_loss = torch.stack(batch_losses).mean().item()
        sync()
        training_seconds += perf_counter() - t0
        if not np.isfinite(epoch_loss):
            raise FloatingPointError(f"Non-finite loss encountered at epoch {epoch} ({args.method})")

        record = dict(epoch=epoch, training_seconds=training_seconds, train_loss=epoch_loss)
        if diagnostic_fn is not None and (epoch == 1 or epoch % args.log_every == 0 or epoch == args.epochs):
            model.eval()
            diag = diagnostic_fn()
            record.update(
                test_mse=float(diag["mse"].mean()),
                test_relative_l2=float(diag["relative_l2"].mean()),
            )
            print(
                f"[{args.method}] Epoch {epoch:4d}/{args.epochs} | "
                f"train_loss={epoch_loss:.5f} | test_mse={record['test_mse']:.3e}",
                flush=True,
            )
        history.append(record)

    model.eval()
    torch.save(
        dict(
            epochs=args.epochs,
            method=args.method,
            seed=args.seed,
            epoch=args.epochs,
            model=model.state_dict(),
            training_seconds=training_seconds,
            residual_factor=config.get("residual_factor"),
        ),
        args.out / "checkpoint.pt",
    )
    return training_seconds, history


def save_outputs(out_dir: Path, config: dict, training_seconds: float, history: list, metrics: dict, **extra):
    """Write training history and final summary metrics to JSON."""
    (out_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    summary = dict(config, training_seconds=training_seconds, scores=summarize_scores(metrics), **extra)
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved run results to {out_dir} (mean nodal MSE = {summary['scores']['mse']['mean']:.3e})")


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--method", choices=METHODS, required=True, help="Training objective.")
    parser.add_argument("--data", type=Path, required=True, help="Directory with prepared .npz data.")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for checkpoints/metrics.")
    parser.add_argument("--device", default="cuda", help="Compute device ('cuda' or 'cpu').")
    parser.add_argument("--precision", choices=("float32", "float64"), default="float32")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--eta-min", type=float, default=1e-7)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=25)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    args = parser.parse_args()

    device, dtype = configure_runtime(args)
    groups = load_shape_archives(args.data, [1])
    group = groups[1]
    train_ids = group["train"]
    test_ids = group["test"]

    data_tensors = make_batch_tensors(groups, {1: train_ids}, device, dtype)
    images, group_idx, coords, matrix, rhs, labels, background, strong_rhs = data_tensors
    boundary = torch.as_tensor(group["boundary"], device=device)
    interior = torch.as_tensor(np.setdiff1d(np.arange(len(group["coords"])), group["boundary"]), device=device)

    model = build_deeponet(seed=args.seed, device=device, dtype=dtype)
    reference = group["labels"][test_ids]

    def objective(ids):
        if args.method == "pinn":
            basis, lap = trunk_with_laplacian(model.trunk_net, coords[0])
            branch = model.branch_net(
                add_spatial_coord_channels(images[ids]).contiguous(memory_format=torch.channels_last)
            )
            pred = branch @ basis.T
            # Normalized coordinates xi = 2x - 1 imply Delta_x = 4 * Delta_xi.
            strong_res = pred - (4.0 / REACTION) * (branch @ lap.T) - strong_rhs[ids]
            bc_res = pred[:, boundary] + background[ids][:, boundary]
            return strong_res[:, interior].square().mean() + bc_res.square().mean()
        pred = predict_nodal(model, images[ids], coords, group_idx[ids])
        if args.method == "data":
            return F.mse_loss(pred, labels[ids])
        return discrete_fem_loss(args.method, pred, matrix, rhs[ids], group_idx[ids])

    def diagnostic():
        pred = evaluate_model(model, group, test_ids, args.batch_size, device, dtype)
        return compute_nodal_metrics(pred, reference)

    config = dict(
        method=args.method,
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        eta_min=args.eta_min,
        grad_clip=1.0,
        train_samples=len(train_ids),
        test_samples=len(test_ids),
        precision=args.precision,
        device=str(device),
    )
    if args.method == "feonet":
        config["residual_factor"] = FEONET_RESIDUAL_FACTOR

    duration, history = run_training_loop(args, device, model, config, objective, diagnostic)
    prediction = evaluate_model(model, group, test_ids, args.batch_size, device, dtype)
    metrics = compute_nodal_metrics(prediction, reference)
    np.savez(
        args.out / "fields.npz",
        prediction=prediction,
        reference=reference,
        sample_id=test_ids + 1,
        coords=group["coords"],
        triangles=group["triangles"],
        parameters=group["parameters"][test_ids],
        **metrics,
    )
    save_outputs(args.out, config, duration, history, metrics)


if __name__ == "__main__":
    main()
