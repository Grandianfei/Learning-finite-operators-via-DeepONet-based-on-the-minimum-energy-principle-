"""Independent linear-triangle (P1) FEM solver and mesh-refinement utilities.

Supports the 2D scalar positive definite negative-permittivity Helmholtz model:
    (-Delta + k0^2 |eps_r|) E_z^s = (Delta - k0^2 |eps_r|) g   in Omega,
    E_z^s = -g                                                 on dOmega,
with mu_r = 1, eps_r = -5, and k0 = 2*pi m^-1 (reaction coefficient 5*(2*pi)^2).

Used for:
  1. Nested uniform mesh refinement (320 -> 1,217 -> 4,745 -> 18,737 nodes)
     in Supplementary Information Section S3 (Tables S3 and S4a).
  2. Independent reference solves on five unseen convex geometries in
     Section 4.2.3 (Fig. 5 and Supplementary Table S1).
"""

from __future__ import annotations

import numpy as np
from matplotlib.tri import Triangulation
from numpy.polynomial.legendre import leggauss
from scipy.sparse import coo_matrix, csr_matrix

REACTION: float = 5.0 * (2.0 * np.pi) ** 2


def gaussian_parameters() -> np.ndarray:
    """Return the 847 elliptical Gaussian triples (w_a, w_b, alpha) per geometry."""
    widths = np.linspace(0.15, 0.25, 11)
    return np.array(
        [(wa, wb, idx * np.pi / 12.0) for idx in range(7) for wa in widths for wb in widths],
        dtype=np.float64,
    )


def evaluate_gaussian(parameters: np.ndarray, xy: np.ndarray):
    """Evaluate the elliptical Gaussian background g, its gradient, and Laplacian.

    Parameters
    ----------
    parameters : np.ndarray
        Array of shape ``(..., 3)`` containing ``(w_a, w_b, alpha)`` in meters and radians.
    xy : np.ndarray
        Physical coordinates in ``[0, 1]^2`` with spatial axis last (length 2).

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        ``(g, grad_g, laplacian_g)`` with sample axis first.
    """
    wa, wb, alpha = np.asarray(parameters, dtype=np.float64).reshape(-1, 3).T
    expand = (slice(None),) + (None,) * (xy.ndim - 1)
    qa, qb = wa[expand] ** -2, wb[expand] ** -2
    cos_a, sin_a = np.cos(alpha)[expand], np.sin(alpha)[expand]
    dx, dy = np.moveaxis(xy - 0.5, -1, 0)
    p = cos_a * dx + sin_a * dy
    q = -sin_a * dx + cos_a * dy
    g = np.exp(-qa * p**2 - qb * q**2)
    gx = -2.0 * (qa * p * cos_a - qb * q * sin_a) * g
    gy = -2.0 * (qa * p * sin_a + qb * q * cos_a) * g
    lap = (4.0 * ((qa * p) ** 2 + (qb * q) ** 2) - 2.0 * (qa + qb)) * g
    return g, np.stack((gx, gy), axis=-1), lap


def boundary_nodes(triangles: np.ndarray) -> np.ndarray:
    """Identify sorted unique node indices lying on the boundary of a triangulation."""
    edges = np.vstack([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    unique_edges, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    return np.unique(unique_edges[counts == 1])


def refine_mesh(coords: np.ndarray, triangles: np.ndarray):
    """Uniformly bisect every triangle into four congruent sub-triangles."""
    edge_pairs = triangles[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    unique_edges, inverse = np.unique(np.sort(edge_pairs, axis=1), axis=0, return_inverse=True)
    midpoints = coords[unique_edges].mean(axis=1)
    refined_coords = np.concatenate((coords, midpoints), axis=0)
    ab, bc, ca = (len(coords) + inverse.reshape(-1, 3)).T
    a, b, c = triangles.T
    refined_triangles = np.concatenate(
        ([a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]), axis=1
    ).T
    return refined_coords, refined_triangles


def build_interpolation_matrix(
    coords: np.ndarray, triangles: np.ndarray, probe_points: np.ndarray
) -> csr_matrix:
    """Construct the sparse P1 interpolation operator from mesh nodes to probe points."""
    vertices = coords[triangles]
    basis = np.concatenate((np.ones((*vertices.shape[:2], 1)), vertices), axis=-1)
    inv_basis = np.linalg.inv(basis)
    oriented = triangles.copy()
    flipped = np.linalg.det(basis) < 0
    oriented[flipped] = oriented[flipped][:, [0, 2, 1]]
    tri_mesh = Triangulation(*coords.T, triangles=oriented)
    cells = tri_mesh.get_trifinder()(*probe_points.T)
    if np.any(cells < 0):
        raise ValueError("All probe points must lie inside the triangulated domain.")
    pts_hom = np.column_stack((np.ones(len(probe_points)), probe_points))
    bary = np.einsum("ni,nij->nj", pts_hom, inv_basis[cells])
    row_idx = np.repeat(np.arange(len(probe_points)), 3)
    return coo_matrix(
        (bary.ravel(), (row_idx, triangles[cells].ravel())),
        shape=(len(probe_points), len(coords)),
    ).tocsr()


class LinearTriangleFEM:
    """Sparse P1 finite element assembler for the 2D SPD negative-permittivity model."""

    def __init__(self, coords: np.ndarray, triangles: np.ndarray, quadrature: int = 4) -> None:
        self.coords = np.asarray(coords, dtype=np.float64)
        self.triangles = np.asarray(triangles, dtype=np.int64)
        self.boundary = boundary_nodes(self.triangles)
        self.interior = np.setdiff1d(np.arange(len(self.coords)), self.boundary)

        vertices = self.coords[self.triangles]
        basis = np.concatenate((np.ones((*vertices.shape[:2], 1)), vertices), axis=-1)
        area = np.abs(np.linalg.det(basis)) / 2.0
        gradients = np.linalg.inv(basis)[:, 1:, :]
        local_stiffness = gradients.transpose(0, 2, 1) @ gradients
        local_mass = REACTION * (np.eye(3) + 1.0) / 12.0
        element_blocks = area[:, None, None] * (local_stiffness + local_mass)

        rows = np.repeat(self.triangles, 3, axis=1)
        cols = np.tile(self.triangles, (1, 3))
        self.full = coo_matrix(
            (element_blocks.ravel(), (rows.ravel(), cols.ravel())),
            shape=(len(self.coords), len(self.coords)),
        ).tocsr()
        self.matrix = self.full[self.interior][:, self.interior].tocsc()
        self.boundary_coupling = self.full[self.interior][:, self.boundary].tocsr()

        # Tensor-product Gauss-Legendre rule mapped onto the reference triangle.
        q_pts, q_wts = leggauss(quadrature)
        u, v = np.meshgrid((q_pts + 1.0) / 2.0, (q_pts + 1.0) / 2.0)
        bary = np.stack(((1.0 - u) * (1.0 - v), u, (1.0 - u) * v), axis=-1).reshape(-1, 3)
        weights = (np.outer(q_wts / 2.0, q_wts / 2.0) * (1.0 - u)).ravel() * 2.0
        self.quad_xy = np.einsum("qi,tix->tqx", bary, vertices) - 0.5
        self.load_weights = weights[:, None] * bary
        self.area = area

    def assemble_load(self, parameters: np.ndarray):
        """Assemble the interior load vector and homogeneous total-field Dirichlet trace -g."""
        wa, wb, alpha = parameters
        x, y = self.quad_xy[..., 0], self.quad_xy[..., 1]
        cos_a, sin_a = np.cos(alpha), np.sin(alpha)
        p = (cos_a * x + sin_a * y) / wa
        q = (-sin_a * x + cos_a * y) / wb
        p2, q2 = p**2, q**2
        rhs_density = np.exp(-p2 - q2) * (
            (4.0 * p2 - 2.0) / wa**2 + (4.0 * q2 - 2.0) / wb**2 - REACTION
        )
        elem_loads = (rhs_density @ self.load_weights) * self.area[:, None]
        b_full = np.bincount(self.triangles.ravel(), elem_loads.ravel(), minlength=len(self.coords))
        boundary_trace = -evaluate_gaussian(parameters, self.coords[self.boundary])[0][0]
        interior_rhs = b_full[self.interior] - self.boundary_coupling @ boundary_trace
        return interior_rhs, boundary_trace

    def restore(self, interior_values: np.ndarray, boundary_values: np.ndarray) -> np.ndarray:
        """Combine interior solution values and boundary trace into a full nodal vector."""
        field = np.zeros(len(self.coords), dtype=np.float64)
        field[self.interior] = interior_values
        field[self.boundary] = boundary_values
        return field
