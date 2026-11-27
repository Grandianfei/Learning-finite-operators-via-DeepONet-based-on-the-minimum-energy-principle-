"""Paired online query latency benchmark: COMSOL 6.0 vs. DeepONet (FP32 / FP16).

Reproduces Table 2 and Supplementary Table S4(b) on identical P1 meshes, test
excitations (42, 42, and 678 queries for Cases I-III), and shared 65x65 interior
extraction probe points.

Workflow:
  1. ``prepare``: Writes COMSOL query CSVs (``points.csv``, ``requests.csv``,
     ``native_settings.txt``) for ``comsol_java/ComsolWorkflow.java``.
  2. Run ``ComsolWorkflow.java`` via ``comsol batch`` on single-core CPU.
  3. ``measure``: Benchmarks DeepONet FP32 & FP16 online queries (input sampling
     + Coons lift, host-device transfer + cached-trunk forward pass, probe extraction).
  4. ``summarize``: Aggregates paired per-stage timings and Table 2 speedups.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

from matplotlib.tri import Triangulation
import numpy as np
import torch

from benchmark_refinement import build_probe_grid
from fem_solver import build_interpolation_matrix
from models import add_spatial_coord_channels, build_deeponet
from train_cases2_3 import coons_square_lift

GROUPS = {
    "case1": ("shape1.npz", "ellipse_case1.mph", 1),
    "case2": ("case2/shape1.npz", "ellipse_case2.mph", 1),
    "case3_shape1": ("case3_square.npz", "ellipse_case1.mph", 1),
    "case3_shape3": ("shape3.npz", "ellipse_case3.mph", 3),
    "case3_shape4": ("shape4.npz", "ellipse_case4.mph", 4),
    "case3_shape5": ("shape5.npz", "ellipse_case5.mph", 5),
}
WARMUPS = 16


def sample_gaussian_image(params: np.ndarray, gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    wa, wb, alpha = params
    c, s = np.cos(alpha), np.sin(alpha)
    p = (c * gx + s * gy) / wa
    q = (-s * gx + c * gy) / wb
    return np.exp(-(p**2) - q**2).astype(np.float32)


def prepare_requests(args) -> None:
    probes_all = build_probe_grid(65)
    with np.load(args.data / "case3_split.npz") as split_file:
        split3 = dict(split_file)

    for group_name, (archive_rel, mph_name, shape_id) in GROUPS.items():
        with np.load(args.data / archive_rel) as mesh:
            xy, tri = (mesh["coords"] + 1.0) / 2.0, mesh["triangles"]
            jac = xy[tri][:, 1:] - xy[tri][:, :1]
            oriented = tri.copy()
            flip = np.linalg.det(jac) < 0
            oriented[flip] = oriented[flip][:, (0, 2, 1)]
            finder = Triangulation(*xy.T, triangles=oriented).get_trifinder()
            probes = probes_all[finder(*probes_all.T) >= 0]

            if group_name.startswith("case3"):
                tr = split3["train"][split3["train"][:, 0] == shape_id, 1]
                te = split3["test"][split3["test"][:, 0] == shape_id, 1]
            else:
                tr, te = mesh["train"], mesh["test"]
            warm = tr[np.linspace(0, len(tr) - 1, WARMUPS, dtype=int)]
            rows = np.r_[warm, te]
            dest = args.out / group_name
            dest.mkdir(parents=True, exist_ok=True)
            model_path = (args.models_dir / mph_name).resolve()
            (dest / "native_settings.txt").write_text(
                f"{model_path}\n0\n{len(xy)}\n{WARMUPS}\n", encoding="utf-8"
            )
            np.savetxt(dest / "points.csv", probes, delimiter=",", fmt="%.17g")
            np.savetxt(
                dest / "requests.csv",
                np.column_stack((rows + 1, mesh["parameters"][rows])),
                delimiter=",",
                fmt=("%d", "%.17g", "%.17g", "%.17g"),
                header="sample_id,wa,wb,theta",
                comments="",
            )
            print(f"Prepared {group_name}: {len(xy)} DoFs, {len(probes)} probes, {len(te)} test queries")


@torch.inference_mode()
def measure_deeponet(args) -> None:
    torch.set_num_threads(1)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    axis = np.linspace(-0.5, 0.5, 128)
    gx, gy = np.meshgrid(axis, axis[::-1])

    checkpoints = {
        "case1": args.runs / "case1" / "energy",
        "case2": args.runs / "case2" / "energy",
        "case3": args.runs / "case3" / "energy",
    }
    for case_name, run_dir in checkpoints.items():
        ckpt = torch.load(run_dir / "checkpoint.pt", map_location="cpu", weights_only=True)
        train_s = float(json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))["training_seconds"])
        for tag, dtype in (("fp32", torch.float32), ("fp16", torch.float16)):
            model = build_deeponet(seed=ckpt.get("seed", 123), device=device, dtype=dtype)
            model.load_state_dict(ckpt["model"])
            model.eval()
            for group_name, (archive_rel, _, _) in GROUPS.items():
                if not group_name.startswith(case_name):
                    continue
                folder = args.out / group_name
                req = np.loadtxt(folder / "requests.csv", delimiter=",", skiprows=1)
                ids, params = req[:, 0].astype(int), req[:, 1:]
                with np.load(args.data / archive_rel) as mesh:
                    xy, tri = (mesh["coords"] + 1.0) / 2.0, mesh["triangles"]
                    mask = mesh["image"][0] != 0
                probes = np.loadtxt(folder / "points.csv", delimiter=",")
                proj = build_interpolation_matrix(xy, tri, probes)
                coords_t = torch.as_tensor(2.0 * xy - 1.0, device=device, dtype=dtype)
                basis = model.trunk_net(coords_t)
                if case_name == "case2":
                    x, y = coords_t.T
                    basis = basis * ((1.0 - x.square()) * (1.0 - y.square()))[:, None]
                if device.type == "cuda":
                    torch.cuda.synchronize(device)

                def single_query(p):
                    t0 = perf_counter()
                    img = sample_gaussian_image(p, gx, gy) * mask
                    lift = coons_square_lift(p[None], xy)[0] if case_name == "case2" else None
                    t1 = perf_counter()
                    inp = torch.as_tensor(img, device=device, dtype=dtype)[None, None]
                    branch = model.branch_net(
                        add_spatial_coord_channels(inp).contiguous(memory_format=torch.channels_last)
                    )
                    field = branch @ basis.T
                    if lift is not None:
                        field = field + torch.as_tensor(lift, device=device, dtype=dtype)
                    nodal = field.cpu().numpy()[0]
                    t2 = perf_counter()
                    extracted = proj @ nodal.astype(np.float64)
                    t3 = perf_counter()
                    return extracted, (t1 - t0, t2 - t1, t3 - t2, t3 - t0)

                for p in params[:WARMUPS]:
                    single_query(p)
                fields, timings = [], []
                for p in params[WARMUPS:]:
                    trials = [single_query(p) for _ in range(args.repeats)]
                    fields.append(trials[-1][0])
                    timings.append(np.mean([t for _, t in trials], axis=0))
                np.savez_compressed(
                    folder / f"deeponet_{tag}.npz",
                    field=np.stack(fields),
                    times=np.stack(timings),
                    sample_id=ids[WARMUPS:],
                    training_s=train_s,
                )
                print(f"{group_name} ({tag}): {1e3 * np.mean(timings, axis=0)[-1]:.3f} ms/query")


def summarize_results(args) -> None:
    records = []
    for group_name, (archive_rel, _, shape_id) in GROUPS.items():
        case_id = int(group_name[4])
        folder = args.out / group_name
        req = np.loadtxt(folder / "requests.csv", delimiter=",", skiprows=1)
        ids = req[WARMUPS:, 0].astype(int)
        probes = np.loadtxt(folder / "points.csv", delimiter=",")
        with np.load(args.data / archive_rel) as mesh:
            xy, tri = (mesh["coords"] + 1.0) / 2.0, mesh["triangles"]
            proj = build_interpolation_matrix(xy, tri, probes)
            ref = (proj @ mesh["labels"][ids - 1].T).T
            dofs, free_dofs = len(xy), len(xy) - len(mesh["boundary"])
        with (folder / "comsol_times.csv").open(newline="", encoding="utf-8") as handle:
            comsol_rows = list(csv.DictReader(handle))

        group_records = [
            dict(
                case=case_id,
                shape=shape_id,
                sample_id=int(sid),
                dofs=dofs,
                free_dofs=free_dofs,
                comsol_solve_ms=1e3 * float(r["update_assemble_solve_s"]),
                comsol_extract_ms=1e3 * float(r["extract_s"]),
                comsol_total_ms=1e3 * float(r["query_s"]),
            )
            for sid, r in zip(ids, comsol_rows)
        ]
        for tag in ("fp32", "fp16"):
            with np.load(folder / f"deeponet_{tag}.npz") as data:
                mses = np.mean((data["field"] - ref) ** 2, axis=1)
                for rec, mse, tm in zip(group_records, mses, data["times"]):
                    rec[f"{tag}_mse"] = float(mse)
                    rec[f"{tag}_input_ms"] = 1e3 * float(tm[0])
                    rec[f"{tag}_fwd_ms"] = 1e3 * float(tm[1])
                    rec[f"{tag}_extract_ms"] = 1e3 * float(tm[2])
                    rec[f"{tag}_total_ms"] = 1e3 * float(tm[3])
                    rec[f"{tag}_train_min"] = float(data["training_s"]) / 60.0
        records.extend(group_records)

    summary = []
    for case_id in (1, 2, 3):
        sub = [r for r in records if r["case"] == case_id]
        comsol_ms = float(np.mean([r["comsol_total_ms"] for r in sub]))
        fp32_ms = float(np.mean([r["fp32_total_ms"] for r in sub]))
        fp16_ms = float(np.mean([r["fp16_total_ms"] for r in sub]))
        summary.append(
            dict(
                case=case_id,
                queries=len(sub),
                avg_dofs=float(np.mean([r["dofs"] for r in sub])),
                avg_free_dofs=float(np.mean([r["free_dofs"] for r in sub])),
                comsol_total_ms=comsol_ms,
                comsol_solve_ms=float(np.mean([r["comsol_solve_ms"] for r in sub])),
                comsol_extract_ms=float(np.mean([r["comsol_extract_ms"] for r in sub])),
                fp32_probe_mse=float(np.mean([r["fp32_mse"] for r in sub])),
                fp32_total_ms=fp32_ms,
                fp32_speedup=comsol_ms / fp32_ms,
                fp16_probe_mse=float(np.mean([r["fp16_mse"] for r in sub])),
                fp16_total_ms=fp16_ms,
                fp16_speedup=comsol_ms / fp16_ms,
                training_min=float(np.mean([r["fp32_train_min"] for r in sub])),
            )
        )
    with (args.out / "table2_timing_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "measure", "summarize"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--models-dir", type=Path, default=Path("comsol_models"))
    parser.add_argument("--out", type=Path, default=Path("outputs/comsol_benchmark"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()

    if args.action == "prepare":
        prepare_requests(args)
    elif args.action == "measure":
        measure_deeponet(args)
    else:
        summarize_results(args)


if __name__ == "__main__":
    main()
