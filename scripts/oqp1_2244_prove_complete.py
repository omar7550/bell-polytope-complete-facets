"""Exact recursive No-Signalling-Bypass Adjacency Decomposition (ADM) prover for (2,2,A,B) Bell polytopes.

Compiles the C11+GMP Double Description (`oqp1_2244_dd.c`) and exact symmetry canonicalizer
(`oqp1_2244_sym.c`) into a temporary build directory, certifies complete NS vertex orbits
and complete local-polytope facet orbits for (2,2,2,2), (2,2,3,3), (2,2,3,4), (2,2,3,5),
and (2,2,4,4), verifies every facet and every two-qubit Q(sqrt(2)) quantum violation using
100% exact arithmetic in `qc_lab.bell_polytope_2244`, and writes exact certificates to
`data/oqp1_2244/`.
"""
from __future__ import annotations

import argparse
import ctypes
import itertools
import json
import math
import subprocess
import tempfile
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from qc_lab.bell_polytope_2244 import (
    build_positivity_ineqs,
    build_scenario,
    effective_outcome_signature,
    exact_nullspace_1d_int,
    exact_rank_q,
    exact_rotate_from_ridge_ineq,
    find_two_qubit_violation_qs2,
    group_order,
    verify_facet_exact,
    verify_ns_vertex_exact,
)

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
DATA_DIR = ROOT / "data" / "oqp1_2244"


def compile_c_libs(build_dir: Path) -> tuple[ctypes.CDLL, ctypes.CDLL]:
    """Compile C11+GMP DD and symmetry canonicalizer into build_dir."""
    dd_so = build_dir / "liboqp1_2244_dd.so"
    sym_so = build_dir / "liboqp1_2244_sym.so"
    subprocess.run(
        [
            "gcc",
            "-std=c11",
            "-O3",
            "-fopenmp",
            "-shared",
            "-fPIC",
            str(SCRIPTS / "oqp1_2244_dd.c"),
            "-lgmp",
            "-o",
            str(dd_so),
        ],
        check=True,
    )
    subprocess.run(
        [
            "gcc",
            "-O3",
            "-shared",
            "-fPIC",
            str(SCRIPTS / "oqp1_2244_sym.c"),
            "-o",
            str(sym_so),
        ],
        check=True,
    )
    dd_lib = ctypes.CDLL(str(dd_so))
    dd_lib.dd_enumerate_cone.argtypes = [
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int),
    ]
    dd_lib.dd_enumerate_cone.restype = ctypes.c_int

    sym_lib = ctypes.CDLL(str(sym_so))
    sym_lib.canon_22ab_facet.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    sym_lib.canon_22ab_facet.restype = ctypes.c_int

    sym_lib.canon_22ab_ns_mask.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    sym_lib.canon_22ab_ns_mask.restype = ctypes.c_int

    sym_lib.canon_under_subgroup.argtypes = [
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    sym_lib.canon_under_subgroup.restype = ctypes.c_int

    sym_lib.filter_stabilizer.argtypes = [
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
    ]
    sym_lib.filter_stabilizer.restype = ctypes.c_int

    return dd_lib, sym_lib


def inc_to_z4(inc: np.ndarray) -> np.ndarray:
    z = np.zeros(4, dtype=np.uint64)
    for idx in np.flatnonzero(inc):
        i = int(idx)
        z[i >> 6] |= np.uint64(1) << np.uint64(i & 63)
    return z


class ExactEngine:
    """Wrapper around C11+GMP DD and symmetry libraries for exact NS-Bypass ADM."""

    def __init__(self, dd_lib: ctypes.CDLL, sym_lib: ctypes.CDLL):
        self.dd = dd_lib
        self.sym = sym_lib

    def dd_facets_of_points(self, V_pts: np.ndarray, max_rays: int = 200000, time_limit: float = 30.0):
        m, dim = V_pts.shape
        d = dim + 1
        A = np.empty((m, d), dtype=np.int64)
        A[:, :dim] = -V_pts
        A[:, dim] = 1
        A_c = np.ascontiguousarray(A, dtype=np.int64)

        out_n = ctypes.c_int(0)
        out_peak = ctypes.c_int(0)
        out_z = np.zeros((max_rays, 4), dtype=np.uint64)
        out_r64 = np.zeros((max_rays, d), dtype=np.int64)
        out_fits64 = np.zeros(max_rays, dtype=np.int32)

        status = self.dd.dd_enumerate_cone(
            A_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            ctypes.c_int(m),
            ctypes.c_int(d),
            ctypes.c_int(max_rays),
            ctypes.c_double(time_limit),
            ctypes.byref(out_n),
            out_z.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            out_r64.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            out_fits64.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.byref(out_peak),
        )
        n = out_n.value
        peak = out_peak.value
        if status != 0:
            return status, None, None, None, peak
        rays_c = []
        rays_b = []
        for i in range(n):
            if out_fits64[i]:
                rays_c.append(tuple(int(x) for x in out_r64[i, :dim]))
                rays_b.append(int(out_r64[i, dim]))
            else:
                z_bits = [idx for idx in range(m) if (int(out_z[i, idx >> 6]) >> (idx & 63)) & 1]
                mat = [V_pts[idx].tolist() + [-1] for idx in z_bits]
                sol = exact_nullspace_1d_int(mat)
                assert sol is not None
                rc, rb = sol[:dim], sol[dim]
                for idx in range(m):
                    if idx not in z_bits:
                        if sum(rc[j] * int(V_pts[idx, j]) for j in range(dim)) > rb:
                            rc = [-x for x in rc]
                            rb = -rb
                        break
                rays_c.append(tuple(rc))
                rays_b.append(rb)
        return 0, rays_c, rays_b, out_z[:n].copy(), peak

    def exact_tangent_rays_cone(self, A_sub: np.ndarray, max_rays: int = 100000, time_limit: float = 60.0):
        m_w, d = A_sub.shape
        if A_sub.dtype != np.int64:
            max_e = max((abs(int(A_sub[i, j])) for i in range(m_w) for j in range(d)), default=0)
            assert max_e < (1 << 62), f"Tangent cone matrix exceeds int64: max_abs={max_e}"
        M_c = np.ascontiguousarray(A_sub, dtype=np.int64)
        out_n = ctypes.c_int(0)
        out_peak = ctypes.c_int(0)
        out_z = np.zeros((max_rays, 4), dtype=np.uint64)
        out_r64 = np.zeros((max_rays, d), dtype=np.int64)
        out_fits64 = np.zeros(max_rays, dtype=np.int32)
        st = self.dd.dd_enumerate_cone(
            M_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            ctypes.c_int(m_w),
            ctypes.c_int(d),
            ctypes.c_int(max_rays),
            ctypes.c_double(time_limit),
            ctypes.byref(out_n),
            out_z.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            out_r64.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            out_fits64.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.byref(out_peak),
        )
        assert st == 0, f"Tangent cone DD failed: status={st}, m={m_w}, d={d}, peak={out_peak.value}"
        n = out_n.value
        fits_mask = (out_fits64[:n] == 1)
        rays_i64 = np.ascontiguousarray(out_r64[:n][fits_mask], dtype=np.int64)
        big_rays: list[tuple[int, ...]] = []
        for i in np.flatnonzero(~fits_mask):
            ii = int(i)
            z_bits = [idx for idx in range(m_w) if (int(out_z[ii, idx >> 6]) >> (idx & 63)) & 1]
            mat = [[int(A_sub[idx, j]) for j in range(d)] for idx in z_bits]
            sol = exact_nullspace_1d_int(mat)
            assert sol is not None
            for idx in range(m_w):
                if idx not in z_bits:
                    dot = sum(int(A_sub[idx, j]) * sol[j] for j in range(d))
                    if dot < 0:
                        sol = [-x for x in sol]
                    if dot != 0:
                        break
            big_rays.append(tuple(sol))
        return rays_i64, big_rays, out_peak.value

    def canon_facet(self, inc: np.ndarray, A: int, B: int):
        g_ord = group_order(A, B)
        arr = np.ascontiguousarray(inc, dtype=np.uint8)
        out = np.zeros(A * A + B * B, dtype=np.uint32)
        stab = self.sym.canon_22ab_facet(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_int(A),
            ctypes.c_int(B),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        )
        assert stab > 0 and g_ord % stab == 0
        return tuple(int(x) for x in out), int(stab), g_ord // int(stab)

    def canon_ns(self, T_2A_2B: np.ndarray, A: int, B: int):
        g_ord = group_order(A, B)
        arr = np.ascontiguousarray(T_2A_2B, dtype=np.uint8)
        out = np.zeros(2 * A + 2 * B, dtype=np.uint32)
        stab = self.sym.canon_22ab_ns_mask(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_int(A),
            ctypes.c_int(B),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        )
        assert stab > 0 and g_ord % stab == 0
        return tuple(int(x) for x in out), int(stab), g_ord // int(stab)

    def canon_subgroup(self, z: np.ndarray, inv_perms: np.ndarray, N: int):
        out_best = np.zeros(4, dtype=np.uint64)
        stab = self.sym.canon_under_subgroup(
            z.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            inv_perms.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_int(inv_perms.shape[0]),
            ctypes.c_int(N),
            out_best.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        )
        return (int(out_best[0]), int(out_best[1]), int(out_best[2]), int(out_best[3])), int(stab)

    def filter_stabilizer(self, z: np.ndarray, inv_perms: np.ndarray, N: int) -> np.ndarray:
        n_perms = inv_perms.shape[0]
        out_idx = np.empty(n_perms, dtype=np.int32)
        cnt = self.sym.filter_stabilizer(
            z.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            inv_perms.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_int(n_perms),
            ctypes.c_int(N),
            out_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        return out_idx[:cnt].copy()


def certify_facet_from_approx(V: np.ndarray, approx_y: np.ndarray, centroid_num: np.ndarray, centroid_den: int):
    N, D = V.shape
    U_f = V.astype(np.float64) - (centroid_num / centroid_den)
    vals = U_f @ approx_y
    max_v = float(vals.max())
    order = np.argsort(-vals)
    chosen = []
    basis_rows = []
    for idx in order:
        if vals[idx] < max_v - 1e-4 and len(chosen) > 0:
            break
        row = np.append(V[idx].astype(np.float64), 1.0)
        if not basis_rows:
            basis_rows.append(row)
            chosen.append(int(idx))
        else:
            M = np.vstack(basis_rows + [row])
            if np.linalg.matrix_rank(M, tol=1e-9) > len(basis_rows):
                basis_rows.append(row)
                chosen.append(int(idx))
                if len(chosen) == D:
                    break
    if len(chosen) < D:
        return None
    mat = [V[i].tolist() + [-1] for i in chosen]
    sol = exact_nullspace_1d_int(mat)
    if sol is None:
        return None
    c = sol[:D]
    b = sol[D]
    dot_cent = sum(c[j] * int(centroid_num[j]) for j in range(D))
    if dot_cent > b * centroid_den:
        c = [-x for x in c]
        b = -b
    elif dot_cent == b * centroid_den:
        return None
    sat = []
    for i in range(N):
        val = sum(c[j] * int(V[i, j]) for j in range(D))
        if val > b:
            return None
        if val == b:
            sat.append(i)
    if len(sat) < D:
        return None
    inc = np.zeros(N, dtype=np.int8)
    inc[sat] = 1
    return tuple(c), int(b), inc


def build_stabilizer_inv_perms_from_G(A: int, B: int, inc: np.ndarray) -> np.ndarray:
    A2 = A * A
    B2 = B * B
    M = inc.reshape(A2, B2)
    perms_A = list(itertools.permutations(range(A)))
    perms_B = list(itertools.permutations(range(B)))
    GA_inv = [
        tuple(p0[a0] * A + p1[a1] if sw == 0 else p0[a1] * A + p1[a0] for a0 in range(A) for a1 in range(A))
        for sw in (0, 1)
        for p0 in perms_A
        for p1 in perms_A
    ]
    GB_inv = [
        tuple(q0[b0] * B + q1[b1] if sw == 0 else q0[b1] * B + q1[b0] for b0 in range(B) for b1 in range(B))
        for sw in (0, 1)
        for q0 in perms_B
        for q1 in perms_B
    ]
    rs_target = tuple(M.sum(axis=1).tolist())
    cs_target = tuple(M.sum(axis=0).tolist())
    bw = [1 << r for r in range(A2)]
    target_cols = [0] * B2
    for r in range(A2):
        w = bw[r]
        for c in range(B2):
            if M[r, c]:
                target_cols[c] |= w
    valid_gA = [p for p in GA_inv if tuple(rs_target[i] for i in p) == rs_target]
    valid_gB = [q for q in GB_inv if tuple(cs_target[j] for j in q) == cs_target]
    inv_list = []
    for pA in valid_gA:
        M_sub = M[list(pA), :]
        col_ints = [0] * B2
        for r in range(A2):
            w = bw[r]
            for c in range(B2):
                if M_sub[r, c]:
                    col_ints[c] |= w
        for qB in valid_gB:
            if all(col_ints[qB[c]] == target_cols[c] for c in range(B2)):
                inv_list.append([pA[r] * B2 + qB[c] for r in range(A2) for c in range(B2)])
    if A == B:
        MT = M.T
        valid_gA_T = [p for p in GA_inv if tuple(cs_target[i] for i in p) == rs_target]
        valid_gB_T = [q for q in GB_inv if tuple(rs_target[j] for j in q) == cs_target]
        for pA in valid_gA_T:
            M_sub = MT[list(pA), :]
            col_ints = [0] * B2
            for r in range(A2):
                w = bw[r]
                for c in range(B2):
                    if M_sub[r, c]:
                        col_ints[c] |= w
            for qB in valid_gB_T:
                if all(col_ints[qB[c]] == target_cols[c] for c in range(B2)):
                    inv_list.append([qB[c] * B2 + pA[r] for r in range(A2) for c in range(B2)])
    return np.ascontiguousarray(np.array(inv_list, dtype=np.uint8))


def restrict_inv_perms(inv_perms: np.ndarray, sat_idx: np.ndarray) -> np.ndarray:
    N = inv_perms.shape[1]
    g2l = np.full(N, 255, dtype=np.uint8)
    for loc_i, glob_i in enumerate(sat_idx):
        g2l[int(glob_i)] = loc_i
    local_perms = g2l[inv_perms[:, sat_idx]]
    assert np.all(local_perms < len(sat_idx))
    return np.ascontiguousarray(local_perms, dtype=np.uint8)


_I64_SAFE = 1 << 60


def _arr_max_abs_i64(arr: np.ndarray) -> int:
    if arr.size == 0:
        return 0
    return max(abs(int(arr.min())), abs(int(arr.max())))


def _exact_matvec_int(A: np.ndarray, x_seq) -> list[int]:
    """Compute exact A @ x with pre-checked int64 fast path and Python int fallback."""
    m, d = A.shape
    if m == 0:
        return []
    if A.dtype == np.int64 and d > 0:
        max_a = _arr_max_abs_i64(A)
        max_x = max((abs(int(v)) for v in x_seq), default=0)
        if max_a == 0 or max_x == 0 or d * max_a * max_x < _I64_SAFE:
            x_arr = np.array([int(v) for v in x_seq], dtype=np.int64)
            return [int(v) for v in (A @ x_arr)]
    return [sum(int(A[i, j]) * int(x_seq[j]) for j in range(d)) for i in range(m)]


def _exact_slacks_int(A: np.ndarray, b: np.ndarray, p_num, p_den: int) -> list[int]:
    """Compute exact b * p_den - A @ p_num with pre-checked int64 fast path and Python int fallback."""
    m, d = A.shape
    if m == 0:
        return []
    abs_den = abs(int(p_den))
    if A.dtype == np.int64 and b.dtype == np.int64 and abs_den < _I64_SAFE:
        max_a = _arr_max_abs_i64(A)
        max_b = _arr_max_abs_i64(b)
        max_p = max((abs(int(v)) for v in p_num), default=0)
        if max_b * abs_den + d * max_a * max_p < _I64_SAFE:
            p_arr = np.array([int(v) for v in p_num], dtype=np.int64)
            res = b * np.int64(p_den) - A @ p_arr
            return [int(v) for v in res]
    return [
        int(b[i]) * int(p_den) - sum(int(A[i, j]) * int(p_num[j]) for j in range(d))
        for i in range(m)
    ]


def _exact_pos_zero_matrix(A_pos: np.ndarray, b_pos: np.ndarray, V_mat: np.ndarray) -> np.ndarray:
    """Compute boolean matrix (b_pos[:, None] - A_pos @ V_mat.T == 0) with int64 pre-check."""
    m, d = A_pos.shape
    n = V_mat.shape[0]
    if m == 0 or n == 0:
        return np.zeros((m, n), dtype=bool)
    if A_pos.dtype == np.int64 and b_pos.dtype == np.int64 and V_mat.dtype == np.int64:
        max_a = _arr_max_abs_i64(A_pos)
        max_b = _arr_max_abs_i64(b_pos)
        max_v = _arr_max_abs_i64(V_mat)
        if max_b + d * max_a * max_v < _I64_SAFE:
            return (b_pos[:, None] - A_pos @ V_mat.T) == 0
    out = np.zeros((m, n), dtype=bool)
    V_py = [[int(V_mat[k, j]) for j in range(d)] for k in range(n)]
    for i in range(m):
        bi = int(b_pos[i])
        ai = [int(A_pos[i, j]) for j in range(d)]
        for k in range(n):
            if sum(ai[j] * V_py[k][j] for j in range(d)) == bi:
                out[i, k] = True
    return out


def induced_pos_inv_perms(V: np.ndarray, A_pos: np.ndarray, b_pos: np.ndarray, H_v_inv: np.ndarray) -> np.ndarray:
    M = len(A_pos)
    comp_to_idx = {}
    comp_lists = []
    for i in range(M):
        bi = int(b_pos[i])
        vals = _exact_matvec_int(V, A_pos[i])
        comp = tuple(v for v, val in enumerate(vals) if bi - val > 0)
        comp_to_idx[frozenset(comp)] = i
        comp_lists.append(comp)
    pos_inv = np.empty((H_v_inv.shape[0], M), dtype=np.uint8)
    for t in range(H_v_inv.shape[0]):
        p = H_v_inv[t]
        for i in range(M):
            pos_inv[t, i] = comp_to_idx[frozenset(int(p[v]) for v in comp_lists[i])]
    return np.ascontiguousarray(pos_inv, dtype=np.uint8)


def substitute_hyperplane_exact(A_pos: np.ndarray, b_pos: np.ndarray, c: tuple[int, ...], b: int, j_drop: int):
    M, D = A_pos.shape
    cj = int(c[j_drop])
    abs_cj = abs(cj)
    sgn_cj = 1 if cj > 0 else -1
    cols = [col for col in range(D) if col != j_drop]
    rows_py: list[list[int]] = []
    rhs_py: list[int] = []
    max_abs = 0
    for i in range(M):
        aij = int(A_pos[i, j_drop])
        row = [abs_cj * int(A_pos[i, k]) - sgn_cj * aij * int(c[k]) for k in cols]
        rhs = abs_cj * int(b_pos[i]) - sgn_cj * aij * int(b)
        g = abs(rhs)
        for x in row:
            g = math.gcd(g, abs(x))
        if g > 1:
            row = [x // g for x in row]
            rhs //= g
        rows_py.append(row)
        rhs_py.append(rhs)
        if abs(rhs) > max_abs:
            max_abs = abs(rhs)
        for x in row:
            if abs(x) > max_abs:
                max_abs = abs(x)
    if max_abs < (1 << 62):
        return np.array(rows_py, dtype=np.int64), np.array(rhs_py, dtype=np.int64)
    A_obj = np.empty((M, D - 1), dtype=object)
    b_obj = np.empty(M, dtype=object)
    for i in range(M):
        A_obj[i, :] = rows_py[i]
        b_obj[i] = rhs_py[i]
    return A_obj, b_obj


def is_positivity_face(V_face: np.ndarray, A_pos_face: np.ndarray, b_pos_face: np.ndarray, sat_idx: np.ndarray) -> bool:
    zero_mat = _exact_pos_zero_matrix(A_pos_face, b_pos_face, V_face[sat_idx])
    zero_on_s = np.all(zero_mat, axis=1)
    if not np.any(zero_on_s):
        return False
    return any(any(int(x) != 0 for x in A_pos_face[idx]) for idx in np.flatnonzero(zero_on_s))


def valid_positivity_facets(eng: ExactEngine, V_face: np.ndarray, A_pos_face: np.ndarray, b_pos_face: np.ndarray, H_v: np.ndarray):
    m_f, dim_f = V_face.shape
    orbits = {}
    checked_keys: set = set()
    for i in range(len(A_pos_face)):
        row = A_pos_face[i]
        rhs = int(b_pos_face[i])
        if not any(int(x) != 0 for x in row):
            continue
        vals = _exact_matvec_int(V_face, row)
        assert max(vals) <= rhs
        sat = [idx for idx, v in enumerate(vals) if v == rhs]
        if len(sat) < dim_f or len(sat) == m_f:
            continue
        inc = np.zeros(m_f, dtype=np.int8)
        inc[sat] = 1
        rk, rs = eng.canon_subgroup(inc_to_z4(inc), H_v, m_f)
        if rk in checked_keys:
            continue
        checked_keys.add(rk)
        diffs = V_face[sat[1:]] - V_face[sat[0]]
        if exact_rank_q(diffs.tolist()) != dim_f - 1:
            continue
        orbits[rk] = (tuple(int(x) for x in row), rhs, inc, rs)
    return list(orbits.values())


def _exact_batch_dots_i64(A: np.ndarray, rays_i64: np.ndarray) -> np.ndarray | None:
    """Return exact int64 matrix rays_i64 @ A.T if provably overflow-free, else None."""
    if len(rays_i64) == 0 or A.dtype != np.int64:
        return None
    d = A.shape[1]
    if d == 0:
        return np.zeros((len(rays_i64), A.shape[0]), dtype=np.int64)
    max_a = _arr_max_abs_i64(A)
    max_r = _arr_max_abs_i64(rays_i64)
    if max_a == 0 or max_r == 0 or d * max_a * max_r < _I64_SAFE:
        return rays_i64 @ A.T
    return None


def prove_ns_vertices_complete(eng: ExactEngine, A: int, B: int):
    V_list, _, D = build_scenario(A, B)
    V = np.array(V_list, dtype=np.int64)
    A_pos_l, b_pos_l, pos_coords = build_positivity_ineqs(A, B)
    A_pos = np.array(A_pos_l, dtype=np.int64)
    b_pos = np.array(b_pos_l, dtype=np.int64)
    M = len(A_pos)
    pos_to_flat = np.array([(x * A + a) * (2 * B) + (y * B + b) for (x, y, a, b) in pos_coords], dtype=np.int32)

    def mask_to_key(zm: np.ndarray):
        T = np.zeros(4 * A * B, dtype=np.uint8)
        T[pos_to_flat[zm.astype(bool)]] = 1
        return eng.canon_ns(T, A, B)

    p0_num = tuple(int(x) for x in V[0])
    z0_slacks = _exact_slacks_int(A_pos, b_pos, p0_num, 1)
    z0 = np.array([1 if v == 0 else 0 for v in z0_slacks], dtype=np.int8)
    k0, s0, o0 = mask_to_key(z0)
    known_ns = {k0: (p0_num, 1, z0, s0, o0)}
    queue = [k0]
    edge_counts = {}

    while queue:
        key = queue.pop(0)
        p_num, p_den, z_mask, stab, orb = known_ns[key]
        act_idx = np.flatnonzero(z_mask)
        rays_i64, big_rays, _ = eng.exact_tangent_rays_cone(-A_pos[act_idx], max_rays=100000, time_limit=60.0)
        edge_counts[key] = len(rays_i64) + len(big_rays)
        slacks = _exact_slacks_int(A_pos, b_pos, p_num, p_den)
        dots_batch = _exact_batch_dots_i64(A_pos, rays_i64)
        ray_items = (
            [(rays_i64[idx], dots_batch[idx]) for idx in range(len(rays_i64))]
            if dots_batch is not None
            else [(d_vec, _exact_matvec_int(A_pos, d_vec)) for d_vec in rays_i64]
        )
        for d_vec in big_rays:
            ray_items.append((d_vec, _exact_matvec_int(A_pos, d_vec)))
        for d_vec, dots in ray_items:
            best_lam = None
            for j in range(M):
                dj = int(dots[j])
                if z_mask[j]:
                    assert dj <= 0
                    continue
                if dj > 0:
                    lam = Fraction(slacks[j], p_den * dj)
                    if best_lam is None or lam < best_lam:
                        best_lam = lam
            assert best_lam is not None and best_lam > 0
            lnum, lden = best_lam.numerator, best_lam.denominator
            nden = p_den * lden
            nnum_raw = [p_num[col] * lden + p_den * lnum * int(d_vec[col]) for col in range(D)]
            g = nden
            for x in nnum_raw:
                g = math.gcd(g, abs(x))
            nden //= g
            nnum = tuple(x // g for x in nnum_raw)
            nslacks = _exact_slacks_int(A_pos, b_pos, nnum, nden)
            assert min(nslacks) == 0
            nz = np.array([1 if v == 0 else 0 for v in nslacks], dtype=np.int8)
            nk, ns, no = mask_to_key(nz)
            if nk not in known_ns:
                known_ns[nk] = (nnum, nden, nz, ns, no)
                queue.append(nk)

    out = []
    for k, (pn, pd, zm, st, ob) in sorted(known_ns.items(), key=lambda kv: (kv[1][1], -kv[1][3])):
        chk = verify_ns_vertex_exact(A_pos_l, b_pos_l, pn, pd)
        assert chk["is_extreme_vertex"]
        out.append(
            {
                "denom": int(pd),
                "active_pos": int(zm.sum()),
                "stab": int(st),
                "orbit": int(ob),
                "edges_certified": int(edge_counts[k]),
                "p_num": list(pn),
            }
        )
    return out


def expand_face_ns_bypass(
    eng: ExactEngine,
    V_face: np.ndarray,
    A_pos_face: np.ndarray,
    b_pos_face: np.ndarray,
    H_v: np.ndarray,
    H_pos: np.ndarray,
    depth: int = 1,
    direct_dd_time: float = 6.0,
    direct_dd_max_rays: int = 120000,
):
    m_f, dim_f = V_face.shape
    n_sym = H_v.shape[0]
    M = len(A_pos_face)

    tlim = direct_dd_time if n_sym >= 16 else max(direct_dd_time * 4.0, 60.0)
    cap = direct_dd_max_rays if n_sym >= 16 else max(direct_dd_max_rays * 2, 300000)
    st, rcs, rbs, rzs, peak = eng.dd_facets_of_points(V_face, max_rays=cap, time_limit=tlim)
    if st == 0:
        orbits = {}
        for rc, rb, rz in zip(rcs, rbs, rzs):
            rk, rs = eng.canon_subgroup(rz, H_v, m_f)
            if rk not in orbits:
                inc = np.zeros(m_f, dtype=np.int8)
                for idx in range(m_f):
                    if (int(rz[idx >> 6]) >> (idx & 63)) & 1:
                        inc[idx] = 1
                orbits[rk] = (rc, rb, inc, rs)
        return list(orbits.values()), {
            "method": f"direct_dd_d{depth}",
            "max_depth": depth,
            "n_facets_raw": int(len(rcs)),
            "n_orbits": int(len(orbits)),
            "peak_rays": int(peak),
        }

    nonzero_pos = np.array([any(int(x) != 0 for x in A_pos_face[i]) for i in range(M)], dtype=bool)
    local_set = {tuple(int(x) for x in V_face[i]) for i in range(m_f)}
    p0_num = tuple(int(x) for x in V_face[0])
    z0_slacks = _exact_slacks_int(A_pos_face, b_pos_face, p0_num, 1)
    z0_mask = np.array([1 if (nonzero_pos[j] and z0_slacks[j] == 0) else 0 for j in range(M)], dtype=np.int8)
    k0, s0 = eng.canon_subgroup(inc_to_z4(z0_mask), H_pos, M)
    ns_known = {k0: (p0_num, 1, z0_mask, s0, True)}
    ns_queue = [k0]

    while ns_queue:
        key = ns_queue.pop(0)
        p_num, p_den, z_mask, stab_w, _ = ns_known[key]
        act_idx = np.flatnonzero(z_mask)
        rays_i64, big_rays, _ = eng.exact_tangent_rays_cone(-A_pos_face[act_idx], max_rays=100000, time_limit=60.0)
        slacks = _exact_slacks_int(A_pos_face, b_pos_face, p_num, p_den)
        dots_batch = _exact_batch_dots_i64(A_pos_face, rays_i64)
        ray_items = (
            [(rays_i64[idx], dots_batch[idx]) for idx in range(len(rays_i64))]
            if dots_batch is not None
            else [(d_vec, _exact_matvec_int(A_pos_face, d_vec)) for d_vec in rays_i64]
        )
        for d_vec in big_rays:
            ray_items.append((d_vec, _exact_matvec_int(A_pos_face, d_vec)))
        for d_vec, dots in ray_items:
            best_lam = None
            for j in range(M):
                if not nonzero_pos[j]:
                    continue
                dj = int(dots[j])
                if z_mask[j]:
                    assert dj <= 0
                    continue
                if dj > 0:
                    lam = Fraction(slacks[j], p_den * dj)
                    if best_lam is None or lam < best_lam:
                        best_lam = lam
            assert best_lam is not None and best_lam > 0
            lnum, lden = best_lam.numerator, best_lam.denominator
            nden = p_den * lden
            nnum_raw = [p_num[col] * lden + p_den * lnum * int(d_vec[col]) for col in range(dim_f)]
            g = nden
            for x in nnum_raw:
                g = math.gcd(g, abs(x))
            nden //= g
            nnum = tuple(x // g for x in nnum_raw)
            nslacks = _exact_slacks_int(A_pos_face, b_pos_face, nnum, nden)
            assert min(nslacks[j] for j in range(M) if nonzero_pos[j]) == 0
            nz_mask = np.array([1 if (nonzero_pos[j] and nslacks[j] == 0) else 0 for j in range(M)], dtype=np.int8)
            nk, ns = eng.canon_subgroup(inc_to_z4(nz_mask), H_pos, M)
            if nk not in ns_known:
                n_loc = (nden == 1 and nnum in local_set)
                ns_known[nk] = (nnum, nden, nz_mask, ns, n_loc)
                ns_queue.append(nk)

    nonlocal_ns = [v for v in ns_known.values() if not v[4]]
    tot_ns_verts = sum(n_sym // v[3] for v in ns_known.values())
    tot_ns_loc = sum(n_sym // v[3] for v in ns_known.values() if v[4])
    assert tot_ns_loc == m_f

    cent_num = V_face.sum(axis=0)
    cent_den = m_f
    cent_f = cent_num / cent_den
    U_f = V_face.astype(np.float64) - cent_f
    b_ub_f = np.ones(m_f, dtype=np.float64)
    bounds_f = [(None, None)] * dim_f
    rng = np.random.default_rng(777 + depth * 997 + m_f)

    known_nonpos = {}
    queue_r = []

    def register_face_facet(rc: tuple[int, ...], rb: int, inc_f: np.ndarray):
        if is_positivity_face(V_face, A_pos_face, b_pos_face, np.flatnonzero(inc_f)):
            return False, True
        rk, rs = eng.canon_subgroup(inc_to_z4(inc_f), H_v, m_f)
        if rk not in known_nonpos:
            known_nonpos[rk] = (rc, rb, inc_f, rs)
            queue_r.append(rk)
            return True, False
        return False, False

    for p_num, p_den, _, _, _ in nonlocal_ns:
        p = np.array(p_num, dtype=np.float64) / float(p_den)
        cert = None
        for attempt in range(60):
            scale = 0.0 if attempt == 0 else (1e-6 * (10.0 ** (attempt % 4)))
            obj = (p - cent_f) + (scale * rng.normal(size=dim_f) if attempt > 0 else 0.0)
            res = linprog(-obj, A_ub=U_f, b_ub=b_ub_f, bounds=bounds_f, method="highs-ds")
            if res.success and (-res.fun) > 1.0 + 1e-9:
                cand = certify_facet_from_approx(V_face, res.x, cent_num, cent_den)
                if cand is not None:
                    rc_cand, rb_cand, inc_cand = cand
                    if sum(rc_cand[j] * p_num[j] for j in range(dim_f)) > rb_cand * p_den:
                        cert = cand
                        break
        assert cert is not None, f"Failed to certify violating facet for NS_face vertex denom={p_den} at d={depth}"
        _, is_pos = register_face_facet(*cert)
        assert not is_pos

    max_r_verts = 0
    sub_depth_used = depth
    V_face_list = V_face.tolist()
    while queue_r:
        queue_r.sort(key=lambda k: int(known_nonpos[k][2].sum()))
        rk = queue_r.pop(0)
        rc, rb, inc_f, rs = known_nonpos[rk]
        r_sat_idx = np.flatnonzero(inc_f)
        if len(r_sat_idx) > max_r_verts:
            max_r_verts = len(r_sat_idx)
        rj_drop = next((j for j in range(dim_f) if abs(rc[j]) == 1), None)
        if rj_drop is None:
            rj_drop = next(j for j in range(dim_f) if rc[j] != 0)
        r_cols = [col for col in range(dim_f) if col != rj_drop]
        V_r = V_face[r_sat_idx][:, r_cols]
        A_pos_r, b_pos_r = substitute_hyperplane_exact(A_pos_face, b_pos_face, rc, rb, rj_drop)

        keep_t = eng.filter_stabilizer(inc_to_z4(inc_f), H_v, m_f)
        assert len(keep_t) == rs
        H_r_v = restrict_inv_perms(np.ascontiguousarray(H_v[keep_t], dtype=np.uint8), r_sat_idx)
        H_r_pos = np.ascontiguousarray(H_pos[keep_t], dtype=np.uint8)

        sub_orbits, sub_stats = expand_face_ns_bypass(
            eng,
            V_r,
            A_pos_r,
            b_pos_r,
            H_r_v,
            H_r_pos,
            depth=depth + 1,
            direct_dd_time=direct_dd_time,
            direct_dd_max_rays=direct_dd_max_rays,
        )
        sub_depth_used = max(sub_depth_used, int(sub_stats.get("max_depth", depth + 1)))
        for s_rc, s_rb, _, _ in sub_orbits:
            nrc, nrb, ninc_list = exact_rotate_from_ridge_ineq(V_face_list, rc, rb, inc_f.tolist(), s_rc, s_rb, rj_drop)
            register_face_facet(nrc, nrb, np.array(ninc_list, dtype=np.int8))

    pos_orbits = valid_positivity_facets(eng, V_face, A_pos_face, b_pos_face, H_v)
    all_orbits = list(known_nonpos.values()) + pos_orbits
    tot_nonpos = sum(n_sym // v[3] for v in known_nonpos.values())
    return all_orbits, {
        "method": f"ns_bypass_d{depth}",
        "max_depth": int(sub_depth_used),
        "ns_face_vertex_orbits": int(len(ns_known)),
        "ns_face_nonlocal_orbits": int(len(nonlocal_ns)),
        "ns_face_total_vertices": int(tot_ns_verts),
        "nonpos_orbits": int(len(known_nonpos)),
        "pos_orbits": int(len(pos_orbits)),
        "nonpos_facets_total": int(tot_nonpos),
        "max_ridge_verts": int(max_r_verts),
    }


def classify_family_name(A: int, B: int, sig: tuple[tuple[int, int], tuple[int, int]]) -> str:
    if sig == ((1, 2), (1, 2)):
        return "positivity"
    if sig == ((2, 2), (2, 2)):
        return "CHSH"
    if sig == ((3, 3), (3, 3)):
        return "I_2233"
    if sig == ((3, 4), (3, 4)):
        return "I_[[3,4],[3,4]]"
    if sig == ((3, 4), (4, 4)):
        return "I_[[3,4],[4,4]]"
    if sig == ((A, A), (B, B)) and A == 4 and B == 4:
        return "I_2244"
    return f"I_{sig}"


def prove_scenario(eng: ExactEngine, A: int, B: int, direct_threshold: int = 120) -> dict:
    t0 = time.time()
    V_list, _, D = build_scenario(A, B)
    V = np.array(V_list, dtype=np.int64)
    N = len(V)
    g_ord = group_order(A, B)
    A_pos_l, b_pos_l, _ = build_positivity_ineqs(A, B)
    A_pos = np.array(A_pos_l, dtype=np.int64)
    b_pos = np.array(b_pos_l, dtype=np.int64)

    # 1. Exact NS extreme vertex classification
    ns_orbits = prove_ns_vertices_complete(eng, A, B)
    tot_ns_verts = sum(o["orbit"] for o in ns_orbits)
    print(f"[({2},{2},{A},{B})] NS complete: {len(ns_orbits)} orbits, {tot_ns_verts:,} vertices", flush=True)

    # 2. Seed positivity (bypassed at depth 0) + violating facets for all nonlocal NS orbits
    pos_c = tuple(int(x) for x in A_pos[0])
    pos_b = int(b_pos[0])
    pos_vals = _exact_matvec_int(V, A_pos[0])
    pos_inc = np.array([1 if v == pos_b else 0 for v in pos_vals], dtype=np.int8)
    pos_key, pos_stab, pos_orb = eng.canon_facet(pos_inc, A, B)

    known = {pos_key: (pos_c, pos_b, int(pos_inc.sum()), pos_stab, pos_orb, pos_inc)}
    expanded = {pos_key}
    queue = []

    def add(c, b, inc):
        key, stab, orb = eng.canon_facet(inc, A, B)
        if key not in known:
            known[key] = (c, b, int(inc.sum()), stab, orb, inc)
            queue.append(key)
            return True, key
        return False, key

    cent_num = V.sum(axis=0)
    cent_den = N
    cent_f = cent_num / cent_den
    U = V.astype(np.float64) - cent_f
    b_ub = np.ones(N, dtype=np.float64)
    bounds = [(None, None)] * D
    rng = np.random.default_rng(12345)

    ns_witnesses = []
    for orb_rec in ns_orbits:
        if orb_rec["denom"] == 1:
            continue
        pn = orb_rec["p_num"]
        pd = orb_rec["denom"]
        p = np.array(pn, dtype=np.float64) / float(pd)
        q = 0.998 * p + 0.002 * cent_f
        cert = None
        for attempt in range(40):
            obj = (q - cent_f) + (1e-4 * rng.normal(size=D) if attempt > 0 else 0.0)
            res = linprog(-obj, A_ub=U, b_ub=b_ub, bounds=bounds, method="highs-ds")
            if res.success and (-res.fun) > 1.0001:
                cand = certify_facet_from_approx(V, res.x, cent_num, cent_den)
                if cand is not None:
                    c_cand, b_cand, inc_cand = cand
                    lhs = sum(c_cand[j] * pn[j] for j in range(D))
                    if lhs > b_cand * pd:
                        cert = cand
                        break
        assert cert is not None
        _, fkey = add(*cert)
        c_w, b_w, _ = cert
        lhs_w = sum(c_w[j] * pn[j] for j in range(D))
        ns_witnesses.append(
            {
                "ns_denom": pd,
                "ns_p_num": pn,
                "facet_c": list(c_w),
                "facet_b": b_w,
                "violation_num": int(lhs_w - b_w * pd),
                "violation_den": int(pd),
            }
        )

    proof_info = {}
    while queue:
        queue.sort(key=lambda k: known[k][2])
        key = queue.pop(0)
        if key in expanded:
            continue
        expanded.add(key)
        c, b, nsat, stab, orb, inc = known[key]
        sat_idx = np.flatnonzero(inc)
        j_drop = next((j for j in range(D) if abs(c[j]) == 1), None)
        if j_drop is None:
            j_drop = next(j for j in range(D) if c[j] != 0)
        cols = [col for col in range(D) if col != j_drop]
        V_sub = V[sat_idx][:, cols]

        if nsat <= direct_threshold:
            st, rcs, rbs, _, peak = eng.dd_facets_of_points(V_sub, max_rays=250000, time_limit=60.0)
            assert st == 0
            adj_set = set()
            for r_c_sub, r_b in zip(rcs, rbs):
                nc, nb, ninc_l = exact_rotate_from_ridge_ineq(V_list, c, b, inc.tolist(), r_c_sub, r_b, j_drop)
                _, nkey = add(nc, nb, np.array(ninc_l, dtype=np.int8))
                adj_set.add(nkey)
            proof_info[key] = {
                "method": "direct_dd_d1",
                "n_ridges": int(len(rcs)),
                "peak_rays": int(peak),
                "n_adj_classes": int(len(adj_set)),
            }
        else:
            A_pos_F, b_pos_F = substitute_hyperplane_exact(A_pos, b_pos, c, b, j_drop)
            H_glob = build_stabilizer_inv_perms_from_G(A, B, inc)
            assert H_glob.shape[0] == stab
            H_f_v = restrict_inv_perms(H_glob, sat_idx)
            H_f_pos = induced_pos_inv_perms(V, A_pos, b_pos, H_glob)
            ridge_orbits, stats = expand_face_ns_bypass(
                eng,
                V_sub,
                A_pos_F,
                b_pos_F,
                H_f_v,
                H_f_pos,
                depth=1,
                direct_dd_time=6.0,
                direct_dd_max_rays=120000,
            )
            adj_set = set()
            for r_c_sub, r_b, _, _ in ridge_orbits:
                nc, nb, ninc_l = exact_rotate_from_ridge_ineq(V_list, c, b, inc.tolist(), r_c_sub, r_b, j_drop)
                _, nkey = add(nc, nb, np.array(ninc_l, dtype=np.int8))
                adj_set.add(nkey)
            stats["n_adj_classes"] = int(len(adj_set))
            proof_info[key] = stats

        print(
            f"  [({2},{2},{A},{B}) OK #{len(proof_info):2d}] |V|={nsat:3d}, |G_f|={stab:6d}, orb={orb:9,d}, "
            f"method={proof_info[key]['method']}, total_classes={len(known)}",
            flush=True,
        )

    # Exact verification & quantum-violation certification of every discovered class
    rows = sorted(known.items(), key=lambda kv: (-kv[1][2], -kv[1][3], kv[0]))
    total_facets = sum(v[4] for v in known.values())
    classes_out = []
    for idx, (k, (c, b, nsat, stab, orb, inc)) in enumerate(rows, 1):
        f_chk = verify_facet_exact(V_list, c, b)
        assert f_chk["is_facet"] and f_chk["n_sat"] == nsat and f_chk["affine_rank"] == D - 1
        sig = effective_outcome_signature(A, B, inc.tolist())
        fam = classify_family_name(A, B, sig)
        q_cert = None
        if k != pos_key:
            q_cert = find_two_qubit_violation_qs2(A, B, c, b)
            assert q_cert is not None and q_cert["violated"], f"No Q(sqrt(2)) qubit violation for class {idx}"
        classes_out.append(
            {
                "id": idx,
                "family": fam,
                "effective_outcomes": [list(sig[0]), list(sig[1])],
                "c": list(c),
                "b": int(b),
                "n_sat": int(nsat),
                "excess": int(nsat - D),
                "affine_rank": int(f_chk["affine_rank"]),
                "stab": int(stab),
                "orbit": int(orb),
                "max_coef": int(max(max(abs(x) for x in c), abs(b))),
                "proof_info": proof_info.get(k, {"method": "depth0_ns_bypass"}),
                "two_qubit_qs2_violation": q_cert,
            }
        )

    print(
        f"*** COMPLETE (2,2,{A},{B}) in {time.time()-t0:.2f}s: "
        f"{len(classes_out)} classes, {total_facets:,} facets, ALL nontrivial violated by exact Q(sqrt(2)) qubits! ***",
        flush=True,
    )
    return {
        "scenario": [2, 2, A, B],
        "dimension_D": D,
        "n_vertices": N,
        "group_order": g_ord,
        "complete": True,
        "n_classes": len(classes_out),
        "total_facets": total_facets,
        "ns_total_vertices": tot_ns_verts,
        "ns_orbits": ns_orbits,
        "ns_violation_witnesses": ns_witnesses,
        "classes": classes_out,
    }


def main():
    parser = argparse.ArgumentParser(description="Exact completeness prover for (2,2,A,B) Bell polytopes.")
    parser.add_argument(
        "--scenarios",
        default="2222,2233,2234,2235,2244",
        help="Comma-separated scenarios from {2222,2233,2234,2235,2244}",
    )
    args = parser.parse_args()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    mapping = {
        "2222": (2, 2, "baseline_2222.json"),
        "2233": (3, 3, "baseline_2233.json"),
        "2234": (3, 4, "baseline_2234.json"),
        "2235": (3, 5, "baseline_2235.json"),
        "2244": (4, 4, "complete_2244.json"),
    }
    with tempfile.TemporaryDirectory(prefix="oqp1_2244_build_") as tmp:
        dd_lib, sym_lib = compile_c_libs(Path(tmp))
        eng = ExactEngine(dd_lib, sym_lib)
        for tok in args.scenarios.split(","):
            tok = tok.strip()
            if not tok:
                continue
            A, B, fname = mapping[tok]
            res = prove_scenario(eng, A, B)
            out_path = DATA_DIR / fname
            out_path.write_text(json.dumps(res, indent=2) + "\n")
            print(f"Wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
