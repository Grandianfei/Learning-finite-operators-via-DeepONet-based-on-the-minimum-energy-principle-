"""Unified evaluation, symmetry deduplication, and publication plotting script.

Provides reproducible evaluation and visualization routines supporting the paper:
  1. Exact P1/P2 finite element mass-matrix spatial L2 error, relative spatial L2
     error, nodal MSE, and normalized energy residual R_E (Table 1, Table S1).
  2. Symmetry-deduplicated test-split sensitivity analysis removing excitations
     that are geometrically equivalent to a training excitation under the symmetry
     group of each domain (Table S2).
  3. Publication figures:
     - Case I--III energy residual convergence, nodal MSE distributions with
       Gaussian-smoothed PCHIP fits, and P1 polynomial field comparisons (Figs. 2--4),
     - Zero-shot unseen-geometry field comparisons (Fig. 5),
     - Controlled four-objective convergence and field comparisons (Figs. S1--S3).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.tri import Triangulation
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import coo_matrix
import torch

from models import add_spatial_coord_channels, build_deeponet
from train_cases2_3 import coons_square_lift

METHOD_LABELS = {
    "data": "Supervised DeepONet",
    "pinn": "Strong-form PINN-DeepONet",
    "energy": "Discrete energy",
    "feonet": "FEONet-type residual",
}

FIELD_NORM = Normalize(0.0, 1.0)
ERROR_SCALES = {
    "case1": (8.0e-4, 4, (0, 2, 4, 6, 8)),
    "case2": (1.86e-3, 4, (0, 5, 10, 15)),
    "case3": (3.0e-3, 3, (0, 0.5, 1.0, 1.5, 2.0, 2.5)),
}

# MATLAB-compatible jet colormap used across all field maps in the manuscript.
MATLAB_JET = ListedColormap(
    np.clip(1.5 - np.abs(np.arange(1, 257)[:, None] / 64.0 - [3.0, 2.0, 1.0]), 0.0, 1.0),
    name="matlab_jet",
)


def configure_publication_style() -> None:
    """Configure Matplotlib defaults for clean vector typography."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "axes.linewidth": 0.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
        }
    )


def element_nodes(triangles: np.ndarray, xy: np.ndarray, order: int) -> np.ndarray:
    """Return element-to-node connectivity for linear (P1) or quadratic (P2) triangles."""
    if order == 1:
        return triangles
    a, b, c, center = triangles.reshape(-1, 4, 3).transpose(1, 0, 2)
    nodes = np.column_stack((a[:, 0], b[:, 1], c[:, 2], center))
    vertices = nodes[:, :3]
    expected_mids = (xy[vertices] + xy[np.roll(vertices, -1, axis=1)]) / 2.0
    if not np.allclose(xy[nodes[:, 3:]], expected_mids, rtol=0.0, atol=1e-10):
        raise ValueError("Subdivided P2 triangles do not match edge midpoints.")
    return nodes


def element_basis(bary: np.ndarray, order: int) -> np.ndarray:
    """Evaluate Lagrange P1 or P2 basis functions at barycentric coordinates."""
    if order == 1:
        return bary
    return np.column_stack((bary * (2.0 * bary - 1.0), 4.0 * bary * np.roll(bary, -1, axis=1)))


def assemble_mass_matrix(coords_ref: np.ndarray, triangles: np.ndarray, order: int = 1):
    """Assemble the exact finite element mass matrix M on physical coordinates [0, 1]^2."""
    xy = (coords_ref + 1.0) / 2.0
    nodes = element_nodes(triangles, xy, order)
    if order == 1:
        local = (np.ones((3, 3)) + np.eye(3)) / 24.0
    else:
        q_pts, q_wts = np.polynomial.legendre.leggauss(3)
        q, w = (q_pts + 1.0) / 2.0, q_wts / 2.0
        r, s = np.meshgrid(q, q)
        quad_weights = np.outer(w, w) * r
        bary = np.stack((1.0 - r, r * (1.0 - s), r * s), axis=-1).reshape(-1, 3)
        basis = element_basis(bary, order)
        local = (basis.T * quad_weights.ravel()) @ basis

    area2 = np.abs(np.linalg.det(xy[nodes[:, 1:3]] - xy[nodes[:, :1]]))
    if np.any(area2 <= 0.0):
        raise ValueError("Degenerate triangle encountered while assembling mass matrix.")
    n_local = order * 3
    row = np.broadcast_to(nodes[:, :, None], (len(nodes), n_local, n_local))
    col = row.transpose(0, 2, 1)
    values = area2[:, None, None] * local
    mass = coo_matrix((values.ravel(), (row.ravel(), col.ravel())), shape=(len(xy), len(xy))).tocsr()
    return mass


def compute_field_metrics(
    prediction: np.ndarray,
    reference: np.ndarray,
    coords_ref: np.ndarray,
    triangles: np.ndarray,
    order: int = 1,
) -> dict[str, np.ndarray]:
    """Compute per-sample nodal MSE, spatial L2 error, and relative spatial L2 error (%)."""
    pred = np.asarray(prediction, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)
    err = pred - ref
    mass = assemble_mass_matrix(coords_ref, triangles, order=order)
    nodal_mse = np.mean(err**2, axis=1)
    spatial_l2 = np.sqrt(np.maximum(np.sum(err * (mass @ err.T).T, axis=1), 0.0))
    ref_l2 = np.sqrt(np.maximum(np.sum(ref * (mass @ ref.T).T, axis=1), 1e-30))
    rel_spatial_l2_pct = 100.0 * spatial_l2 / ref_l2
    return {
        "nodal_mse": nodal_mse,
        "spatial_l2": spatial_l2,
        "rel_spatial_l2_pct": rel_spatial_l2_pct,
    }


def compute_normalized_energy_residual(
    prediction: np.ndarray,
    reference: np.ndarray,
    matrix_pec: np.ndarray,
    rhs_pec: np.ndarray,
) -> float:
    """Compute R_E = |E_pred - E_FEM| / |E_FEM| aggregated over a sample set."""
    pred = np.asarray(prediction, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)
    mat = np.asarray(matrix_pec, dtype=np.float64)
    rhs = np.asarray(rhs_pec, dtype=np.float64)
    e_pred = 0.5 * np.sum((pred @ mat) * pred, axis=1) - np.sum(pred * rhs, axis=1)
    e_ref = 0.5 * np.sum((ref @ mat) * ref, axis=1) - np.sum(ref * rhs, axis=1)
    return float(abs(e_pred.sum() - e_ref.sum()) / abs(e_ref.sum()))


def gaussian_quadratic_signature(wa: float, wb: float, alpha: float, digits: int = 9) -> tuple[float, float, float]:
    """Return a canonical quadratic-form signature for an elliptical Gaussian excitation.

    Two triples (w_a, w_b, alpha) produce the exact same background field g(x, y)
    if and only if their 2x2 symmetric exponent matrices Q = R(alpha)^T diag(w_a^-2, w_b^-2) R(alpha)
    coincide (for example, swapping w_a and w_b while shifting alpha by pi/2, or any angle
    when w_a == w_b).
    """
    c, s = np.cos(alpha), np.sin(alpha)
    qa, qb = wa**-2, wb**-2
    qxx = qa * c * c + qb * s * s
    qyy = qa * s * s + qb * c * c
    qxy = (qa - qb) * c * s
    return (round(float(qxx), digits), round(float(qyy), digits), round(float(qxy), digits))


def deduplicated_test_mask(
    train_parameters: np.ndarray,
    test_parameters: np.ndarray,
    train_shapes: np.ndarray | None = None,
    test_shapes: np.ndarray | None = None,
) -> np.ndarray:
    """Identify test samples whose exact excitation field does not appear in the training set.

    Reproduces the symmetry-deduplicated sensitivity analysis reported in
    Supplementary Information Section S2 and Table S2.
    """
    if train_shapes is None:
        train_shapes = np.ones(len(train_parameters), dtype=np.int64)
    if test_shapes is None:
        test_shapes = np.ones(len(test_parameters), dtype=np.int64)

    seen = {
        (int(shape), gaussian_quadratic_signature(wa, wb, alpha))
        for shape, (wa, wb, alpha) in zip(train_shapes, train_parameters)
    }
    return np.array(
        [
            (int(shape), gaussian_quadratic_signature(wa, wb, alpha)) not in seen
            for shape, (wa, wb, alpha) in zip(test_shapes, test_parameters)
        ],
        dtype=bool,
    )


class FieldRasterizer:
    """Sample a P1 or P2 finite element polynomial on a high-resolution image grid."""

    def __init__(self, coords_ref: np.ndarray, triangles: np.ndarray, order: int = 1, pixels: int = 640) -> None:
        xy = (coords_ref + 1.0) / 2.0
        nodes = element_nodes(triangles, xy, order)
        vertices = nodes[:, :3].copy()
        local_xy = xy[vertices]
        affine = np.concatenate((np.ones((*local_xy.shape[:2], 1)), local_xy), axis=-1)
        flipped = np.linalg.det(affine) < 0.0
        vertices[flipped] = vertices[flipped][:, (0, 2, 1)]
        locator = Triangulation(*xy.T, triangles=vertices).get_trifinder()

        axis = (np.arange(pixels) + 0.5) / pixels
        gx, gy = np.meshgrid(axis, axis)
        cells = locator(gx, gy)
        self.inside = cells >= 0
        found = cells[self.inside]
        pts = np.column_stack((np.ones(len(found)), gx[self.inside], gy[self.inside]))
        bary = np.einsum("ni,nij->nj", pts, np.linalg.inv(affine)[found])
        self.weights = element_basis(bary, order)
        self.nodes = nodes[found]

    def magnitude(self, nodal: np.ndarray) -> np.ndarray:
        """Rasterize |u_h(x, y)| while preserving NaN outside the domain."""
        image = np.full(self.inside.shape, np.nan, dtype=np.float32)
        image[self.inside] = np.abs(np.einsum("ni,ni->n", self.weights, nodal[self.nodes]))
        return image


@torch.no_grad()
def evaluate_checkpoint_split(
    checkpoint_path: Path,
    dataset_npz: Path,
    *,
    hard_bc_mode: str = "none",
    device: str = "cpu",
    batch_size: int = 64,
) -> dict[str, dict[str, np.ndarray | float]]:
    """Evaluate a trained DeepONet checkpoint on both train and test splits of a single-shape NPZ."""
    dev = torch.device(device)
    model = build_deeponet(device=dev, dtype=torch.float32)
    state = torch.load(checkpoint_path, map_location=dev, weights_only=True)
    model.load_state_dict(state["model"] if "model" in state else state)
    model.eval()

    with np.load(dataset_npz) as data:
        coords = data["coords"].astype(np.float64)
        triangles = data["triangles"]
        images = data["image"].astype(np.float32)
        labels = data["labels"].astype(np.float64)
        parameters = data["parameters"].astype(np.float64)
        matrix_pec = data["matrix_pec"].astype(np.float64)
        rhs_pec = data["rhs_pec"].astype(np.float64)
        total_boundary = (
            float(data["total_boundary"])
            if "total_boundary" in data
            else (1.0 if hard_bc_mode == "coons" else 0.0)
        )
        splits = {"train": data["train"], "test": data["test"]}

    coords_t = torch.from_numpy(coords.astype(np.float32)).to(dev)
    basis = model.trunk_net(coords_t)
    all_lift = None
    if hard_bc_mode == "coons":
        xi, eta = coords_t.T
        phi = ((1.0 - xi.square()) * (1.0 - eta.square()))[:, None]
        basis = basis * phi
        all_lift, _ = coons_square_lift(parameters, (coords + 1.0) / 2.0, total_boundary=total_boundary)

    results = {}
    for split_name, indices in splits.items():
        preds = []
        for start in range(0, len(indices), batch_size):
            batch_idx = indices[start : start + batch_size]
            img_t = torch.from_numpy(images[batch_idx]).to(dev).unsqueeze(1)
            branch = model.branch_net(
                add_spatial_coord_channels(img_t).contiguous(memory_format=torch.channels_last)
            )
            pred_t = branch @ basis.T
            if all_lift is not None:
                pred_t = pred_t + torch.from_numpy(all_lift[batch_idx].astype(np.float32)).to(dev)
            preds.append(pred_t.cpu().numpy().astype(np.float64))
        pred_arr = np.concatenate(preds, axis=0)
        ref_arr = labels[indices]
        metrics = compute_field_metrics(pred_arr, ref_arr, coords, triangles, order=1)
        re_val = compute_normalized_energy_residual(pred_arr, ref_arr, matrix_pec, rhs_pec[indices])
        results[split_name] = {
            "prediction": pred_arr,
            "reference": ref_arr,
            "nodal_mse": metrics["nodal_mse"],
            "spatial_l2": metrics["spatial_l2"],
            "rel_spatial_l2_pct": metrics["rel_spatial_l2_pct"],
            "energy_residual": re_val,
        }
    return results


def plot_mse_histogram(
    ax: plt.Axes,
    train_mse: np.ndarray,
    test_mse: np.ndarray,
    *,
    nbins: int = 40,
    xlim: tuple[float, float] | None = None,
) -> None:
    """Plot log-spaced MSE probability histogram with Gaussian-smoothed PCHIP fits (Figs. 2e--4e)."""
    all_vals = np.concatenate([train_mse, test_mse])
    lo = xlim[0] if xlim else 10.0 ** np.floor(np.log10(np.min(all_vals)))
    hi = xlim[1] if xlim else 10.0 ** np.ceil(np.log10(np.max(all_vals)))
    edges = np.logspace(np.log10(lo), np.log10(hi), nbins + 1)
    centers = np.sqrt(edges[:-1] * edges[1:])
    widths = np.diff(edges)
    x_fine = np.logspace(np.log10(centers[0]), np.log10(centers[-1]), 300)

    for vals, bar_color, line_color, bar_label, fit_label in (
        (train_mse, (0.2, 0.4, 0.9), (0.0, 0.2, 0.8), "Train", "Train Fit"),
        (test_mse, (0.9, 0.2, 0.2), (0.8, 0.0, 0.0), "Test", "Test Fit"),
    ):
        counts, _ = np.histogram(vals, bins=edges)
        probs = counts / max(len(vals), 1)
        ax.bar(edges[:-1], probs, width=widths, align="edge", color=bar_color, alpha=0.30, label=bar_label)
        smoothed = gaussian_filter1d(probs, sigma=2.0, mode="nearest")
        curve = np.maximum(PchipInterpolator(np.log10(centers), smoothed)(np.log10(x_fine)), 0.0)
        ax.plot(x_fine, curve, color=line_color, lw=1.6, label=fit_label)

    ax.set_xscale("log")
    ax.set_xlim(lo, hi)
    ax.set_xlabel("MSE", fontsize=9)
    ax.set_ylabel("Proportion", fontsize=9)
    ax.set_title("MSE Distribution", fontsize=10, fontweight="bold")
    ax.tick_params(direction="in", which="both", labelsize=8)
    ax.grid(True, which="major", ls=":", alpha=0.45)
    ax.legend(frameon=True, fontsize=7.5, loc="upper left")


def plot_convergence_curve(
    ax: plt.Axes,
    history_json: Path,
    train_ref_energy: float,
    final_test_re: float,
    title: str = "Normalized Energy Residual Convergence",
) -> None:
    """Plot per-epoch training R_E and every-25-epoch test mean nodal MSE (Figs. 2c--4c)."""
    hist = json.loads(history_json.read_text(encoding="utf-8"))
    epochs = np.array([row["epoch"] for row in hist], dtype=np.int64)
    train_loss = np.array([row["train_loss"] for row in hist], dtype=np.float64)
    train_re = np.abs(train_loss - train_ref_energy) / abs(train_ref_energy)

    test_epochs = np.array([row["epoch"] for row in hist if "test_mse" in row], dtype=np.int64)
    test_mse = np.array([row["test_mse"] for row in hist if "test_mse" in row], dtype=np.float64)

    l1 = ax.semilogy(epochs, train_re, color="#1f77b4", lw=1.35, label=r"Train Residual ($R_E$)")
    l2 = ax.semilogy(
        [epochs[-1]],
        [final_test_re],
        marker="D",
        ms=5.0,
        color="#d62728",
        linestyle="none",
        label=r"Final Test $R_E$",
    )
    ax.set_xlabel("Epoch", fontsize=9)
    ax.set_ylabel(r"Normalized Energy Residual ($R_E$)", fontsize=8.5, color="#1f77b4")
    ax.tick_params(axis="y", colors="#1f77b4", labelsize=8)
    ax.tick_params(axis="x", labelsize=8)
    ax.grid(True, which="both", ls=":", alpha=0.45)
    ax.set_title(title, fontsize=10, fontweight="bold")

    ax2 = ax.twinx()
    l3 = ax2.semilogy(
        test_epochs,
        test_mse,
        color="#ff7f0e",
        lw=1.2,
        ls="--",
        marker="o",
        ms=2.5,
        label="Test Mean Nodal MSE",
    )
    ax2.set_ylabel("Test Mean Nodal MSE", fontsize=8.5, color="#d95f02")
    ax2.tick_params(axis="y", colors="#d95f02", labelsize=8)

    lines = l1 + l2 + l3
    ax.legend(lines, [ln.get_label() for ln in lines], frameon=True, fontsize=7.5, loc="upper right")


def plot_unseen_grid(unseen_dir: Path, out_pdf: Path, sample_id: int = 294) -> None:
    """Reproduce Fig. 5 (zero-shot unseen-geometry field comparisons with shared colorbars)."""
    configure_publication_style()
    with (unseen_dir / "geometry_scores.csv").open(encoding="utf-8", newline="") as handle:
        entries = list(csv.DictReader(handle))

    err_norm = Normalize(0.0, ERROR_SCALES["case3"][0])
    fig, axes = plt.subplots(3, len(entries), figsize=(11.5, 6.2), gridspec_kw={"wspace": 0.08, "hspace": 0.12})
    for col, entry in enumerate(entries):
        with np.load(unseen_dir / f"{entry['geometry']}.npz") as fit:
            idx = int(np.flatnonzero(fit["sample_id"] == sample_id)[0])
            coords, tris = fit["coords"], fit["triangles"]
            truth, pred = fit["reference"][idx], fit["prediction"][idx]
        raster = FieldRasterizer(coords, tris, order=1, pixels=512)
        maps = (raster.magnitude(truth), raster.magnitude(pred), raster.magnitude(pred - truth))
        norms = (FIELD_NORM, FIELD_NORM, err_norm)
        for row, (img, norm) in enumerate(zip(maps, norms)):
            ax = axes[row, col]
            ax.imshow(img, origin="lower", extent=(0, 1, 0, 1), norm=norm, cmap=MATLAB_JET, interpolation="none")
            ax.set_aspect("equal")
            ax.set_axis_off()
            if row == 0:
                ax.set_title(entry["name"], fontsize=9.5, fontweight="bold")
    for row, row_label in enumerate(("FEM", "Discrete energy", r"$|\Delta E_z^s|$")):
        axes[row, 0].text(-0.18, 0.5, row_label, transform=axes[row, 0].transAxes, va="center", ha="right", fontsize=9)

    fig.subplots_adjust(right=0.90)
    cax_field = fig.add_axes([0.92, 0.40, 0.016, 0.48])
    cax_err = fig.add_axes([0.92, 0.12, 0.016, 0.22])
    fig.colorbar(mpl.cm.ScalarMappable(norm=FIELD_NORM, cmap=MATLAB_JET), cax=cax_field, label=r"$|E_z^s|$")
    fig.colorbar(mpl.cm.ScalarMappable(norm=err_norm, cmap=MATLAB_JET), cax=cax_err, label=r"$|\Delta E_z^s|$", extend="max")
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"Saved {out_pdf}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_eval = sub.add_parser("eval-checkpoint", help="Evaluate one checkpoint on train and test splits.")
    p_eval.add_argument("--checkpoint", type=Path, required=True)
    p_eval.add_argument("--dataset", type=Path, required=True)
    p_eval.add_argument("--hard-bc", choices=("none", "coons"), default="none")
    p_eval.add_argument("--device", type=str, default="cpu")
    p_eval.add_argument("--out-json", type=Path, default=None)

    p_dedup = sub.add_parser("dedup-check", help="Run symmetry-deduplicated test evaluation (Table S2).")
    p_dedup.add_argument("--dataset", type=Path, required=True)
    p_dedup.add_argument("--fields", type=Path, required=True, help="fields.npz produced by training script.")

    p_unseen = sub.add_parser("plot-unseen", help="Plot Fig. 5 from unseen-geometry evaluation outputs.")
    p_unseen.add_argument("--unseen-dir", type=Path, required=True)
    p_unseen.add_argument("--out", type=Path, default=Path("figures/fig5_unseen_geometries.pdf"))
    p_unseen.add_argument("--sample-id", type=int, default=294)

    args = parser.parse_args()
    if args.command == "eval-checkpoint":
        res = evaluate_checkpoint_split(
            args.checkpoint, args.dataset, hard_bc_mode=args.hard_bc, device=args.device
        )
        summary = {
            split: {
                "samples": int(len(vals["nodal_mse"])),
                "mean_nodal_mse": float(np.mean(vals["nodal_mse"])),
                "mean_spatial_l2": float(np.mean(vals["spatial_l2"])),
                "mean_rel_spatial_l2_pct": float(np.mean(vals["rel_spatial_l2_pct"])),
                "normalized_energy_residual": float(vals["energy_residual"]),
            }
            for split, vals in res.items()
        }
        print(json.dumps(summary, indent=2))
        if args.out_json is not None:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    elif args.command == "dedup-check":
        with np.load(args.dataset) as ds, np.load(args.fields) as fd:
            train_params = ds["parameters"][ds["train"]]
            test_params = ds["parameters"][ds["test"]]
            mask = deduplicated_test_mask(train_params, test_params)
            metrics = compute_field_metrics(fd["prediction"], fd["reference"], fd["coords"], fd["triangles"], order=1)
        summary = {
            "total_test_samples": int(len(mask)),
            "unique_test_samples": int(mask.sum()),
            "full_mean_nodal_mse": float(metrics["nodal_mse"].mean()),
            "unique_mean_nodal_mse": float(metrics["nodal_mse"][mask].mean()),
            "full_mean_rel_spatial_l2_pct": float(metrics["rel_spatial_l2_pct"].mean()),
            "unique_mean_rel_spatial_l2_pct": float(metrics["rel_spatial_l2_pct"][mask].mean()),
        }
        print(json.dumps(summary, indent=2))

    elif args.command == "plot-unseen":
        plot_unseen_grid(args.unseen_dir, args.out, sample_id=args.sample_id)


if __name__ == "__main__":
    main()
