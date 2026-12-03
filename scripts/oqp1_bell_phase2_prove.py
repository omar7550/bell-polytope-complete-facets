"""Exact recursive No-Signalling-Bypass Adjacency Decomposition (ADM) prover for general (X,Y,A,B) Bell polytopes.

Compiles the C11+GMP Double Description (`oqp1_bell_phase2_dd.c`) and exact general symmetry
canonicalizer/stabilizer engine (`oqp1_bell_phase2_sym.c`) into a temporary build directory,
certifies complete NS vertex orbits and complete local-polytope facet orbits for arbitrary
bipartite scenarios (X,Y,A,B), verifies every facet and every exact quantum violation
(OQP #26.B, over Q(sqrt(2)) or exact rational Cayley projective strategies over Q) with
zero floats in any certificate, and writes exact JSON certificates to `data/oqp1_bell_phase2/`.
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

from qc_lab.bell_polytope_general import (
    build_positivity_ineqs,
    build_scenario,
    effective_outcome_signature,
    exact_nullspace_1d_int,
    exact_rank_q,
    exact_rotate_from_ridge_ineq,
    find_two_qubit_violation_qs2_general,
    group_order,
    verify_facet_exact,
    verify_ns_vertex_exact,
    verify_rational_projective_violation,
)

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
DATA_DIR = ROOT / "data" / "oqp1_bell_phase2"


def compile_c_libs(build_dir: Path) -> tuple[ctypes.CDLL, ctypes.CDLL]:
    """Compile C11+GMP DD and general symmetry libraries into build_dir."""
    dd_so = build_dir / "liboqp1_bell_phase2_dd.so"
    sym_so = build_dir / "liboqp1_bell_phase2_sym.so"
    subprocess.run(
        [
            "gcc",
            "-std=c11",
            "-O3",
            "-fopenmp",
            "-shared",
            "-fPIC",
            str(SCRIPTS / "oqp1_bell_phase2_dd.c"),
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
            "-fopenmp",
            "-shared",
            "-fPIC",
            str(SCRIPTS / "oqp1_bell_phase2_sym.c"),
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
    sym_lib.canon_general_facet.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_int),
    ]
    sym_lib.canon_general_facet.restype = ctypes.c_int64

    sym_lib.canon_general_ns_mask.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_int),
    ]
    sym_lib.canon_general_ns_mask.restype = ctypes.c_int64

    sym_lib.canon_under_subgroup_u16.argtypes = [
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    sym_lib.canon_under_subgroup_u16.restype = ctypes.c_int

    sym_lib.filter_stabilizer_u16.argtypes = [
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
    ]
    sym_lib.filter_stabilizer_u16.restype = ctypes.c_int

    sym_lib.build_stabilizer_general.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.c_int,
    ]
    sym_lib.build_stabilizer_general.restype = ctypes.c_int64

    sym_lib.batch_shoot_ns_face_rays.argtypes = [
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int32),
    ]
    sym_lib.batch_shoot_ns_face_rays.restype = None

    sym_lib.batch_shoot_ns_global_rays.argtypes = [
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int32),
    ]
    sym_lib.batch_shoot_ns_global_rays.restype = None

    sym_lib.build_ns_stabilizer_general.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.c_int,
    ]
    sym_lib.build_ns_stabilizer_general.restype = ctypes.c_int64

    return dd_lib, sym_lib


def inc_to_z(inc: np.ndarray, n_words: int) -> np.ndarray:
    z = np.zeros(n_words, dtype=np.uint64)
    for idx in np.flatnonzero(inc):
        i = int(idx)
        z[i >> 6] |= np.uint64(1) << np.uint64(i & 63)
    return z


class ExactEngineGeneral:
    """Wrapper around generalized C11+GMP DD and symmetry libraries."""

    def __init__(self, dd_lib: ctypes.CDLL, sym_lib: ctypes.CDLL):
        self.dd = dd_lib
        self.sym = sym_lib

    def dd_facets_of_points(self, V_pts: np.ndarray, max_rays: int = 200000, time_limit: float = 30.0):
        m, dim = V_pts.shape
        d = dim + 1
        n_words = max(1, (m + 63) >> 6)
        A = np.empty((m, d), dtype=np.int64)
        A[:, :dim] = -V_pts
        A[:, dim] = 1
        A_c = np.ascontiguousarray(A, dtype=np.int64)

        out_n = ctypes.c_int(0)
        out_peak = ctypes.c_int(0)
        out_z = np.zeros((max_rays, n_words), dtype=np.uint64)
        out_r64 = np.zeros((max_rays, d), dtype=np.int64)
        out_fits64 = np.zeros(max_rays, dtype=np.int32)

        status = self.dd.dd_enumerate_cone(
            A_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            ctypes.c_int(m),
            ctypes.c_int(d),
            ctypes.c_int(n_words),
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

    def exact_tangent_rays_cone(self, A_sub: np.ndarray, max_rays: int = 400000, time_limit: float = 120.0):
        m_w, d = A_sub.shape
        n_words = max(1, (m_w + 63) >> 6)
        if A_sub.dtype != np.int64:
            max_e = max((abs(int(A_sub[i, j])) for i in range(m_w) for j in range(d)), default=0)
            assert max_e < (1 << 62), f"Tangent cone matrix exceeds int64: max_abs={max_e}"
        M_c = np.ascontiguousarray(A_sub, dtype=np.int64)
        out_n = ctypes.c_int(0)
        out_peak = ctypes.c_int(0)
        out_z = np.zeros((max_rays, n_words), dtype=np.uint64)
        out_r64 = np.zeros((max_rays, d), dtype=np.int64)
        out_fits64 = np.zeros(max_rays, dtype=np.int32)
        st = self.dd.dd_enumerate_cone(
            M_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            ctypes.c_int(m_w),
            ctypes.c_int(d),
            ctypes.c_int(n_words),
            ctypes.c_int(max_rays),
            ctypes.c_double(time_limit),
            ctypes.byref(out_n),
            out_z.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            out_r64.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            out_fits64.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.byref(out_peak),
        )
        if st != 0:
            return st, None, None, out_peak.value
        n = out_n.value
        fits_mask = (out_fits64[:n] == 1)
        rays_i64 = np.ascontiguousarray(out_r64[:n][fits_mask], dtype=np.int64)
        big_rays: list[tuple[int, ...]] = []
        for i in np.flatnonzero(~fits_mask):
            ii = int(i)
            z_bits = [idx for idx in range(m_w) if (int(out_z[ii, idx >> 6]) >> (idx & 63)) & 1]
            mat = [A_sub[idx].tolist() for idx in z_bits]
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
        return 0, rays_i64, big_rays, out_peak.value

    def batch_shoot_ns_face(
        self,
        rays_i64: np.ndarray,
        A_pos: np.ndarray,
        slacks: np.ndarray,
        nonzero_pos: np.ndarray,
        z_mask: np.ndarray,
        H_pos: np.ndarray,
        n_words_pos: int,
    ):
        K, dim = rays_i64.shape
        M = len(A_pos)
        out_keys = np.empty((K, n_words_pos), dtype=np.uint64)
        out_stabs = np.empty(K, dtype=np.int32)
        out_bs = np.empty(K, dtype=np.int64)
        out_bu = np.empty(K, dtype=np.int64)
        out_fb = np.empty(K, dtype=np.int32)
        if K == 0:
            return out_keys, out_stabs, out_bs, out_bu, out_fb
        A_c = np.ascontiguousarray(A_pos, dtype=np.int64)
        s_c = np.ascontiguousarray(slacks, dtype=np.int64)
        nz_c = np.ascontiguousarray(nonzero_pos, dtype=np.uint8)
        zm_c = np.ascontiguousarray(z_mask, dtype=np.uint8)
        self.sym.batch_shoot_ns_face_rays(
            rays_i64.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            ctypes.c_int(K),
            ctypes.c_int(dim),
            A_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            s_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            nz_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            zm_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_int(M),
            ctypes.c_int(n_words_pos),
            H_pos.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            ctypes.c_int(H_pos.shape[0]),
            out_keys.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            out_stabs.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_bs.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            out_bu.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            out_fb.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        return out_keys, out_stabs, out_bs, out_bu, out_fb

    def batch_shoot_ns_global(
        self,
        rays_i64: np.ndarray,
        A_pos: np.ndarray,
        slacks: np.ndarray,
        z_mask: np.ndarray,
        pos_to_flat: np.ndarray,
        X: int,
        Y: int,
        A: int,
        B: int,
    ):
        K, dim = rays_i64.shape
        key_stride = X * A + Y * B
        out_keys = np.empty((K, key_stride), dtype=np.uint32)
        out_stabs = np.empty(K, dtype=np.int64)
        out_bs = np.empty(K, dtype=np.int64)
        out_bu = np.empty(K, dtype=np.int64)
        out_fb = np.empty(K, dtype=np.int32)
        if K == 0:
            return out_keys, out_stabs, out_bs, out_bu, out_fb
        A_c = np.ascontiguousarray(A_pos, dtype=np.int64)
        s_c = np.ascontiguousarray(slacks, dtype=np.int64)
        zm_c = np.ascontiguousarray(z_mask, dtype=np.uint8)
        ptf_c = np.ascontiguousarray(pos_to_flat, dtype=np.int32)
        self.sym.batch_shoot_ns_global_rays(
            rays_i64.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            ctypes.c_int(K),
            ctypes.c_int(dim),
            A_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            s_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            zm_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ptf_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.c_int(X),
            ctypes.c_int(Y),
            ctypes.c_int(A),
            ctypes.c_int(B),
            out_keys.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            ctypes.c_int(key_stride),
            out_stabs.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            out_bs.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            out_bu.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            out_fb.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        return out_keys, out_stabs, out_bs, out_bu, out_fb

    def canon_facet(self, inc: np.ndarray, X: int, Y: int, A: int, B: int):
        g_ord = group_order(X, Y, A, B)
        arr = np.ascontiguousarray(inc, dtype=np.uint8)
        out = np.zeros(A**X + B**Y, dtype=np.uint32)
        out_len = ctypes.c_int(0)
        stab = int(
            self.sym.canon_general_facet(
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.c_int(X),
                ctypes.c_int(Y),
                ctypes.c_int(A),
                ctypes.c_int(B),
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                ctypes.byref(out_len),
            )
        )
        assert stab > 0 and g_ord % stab == 0, f"Invalid stab={stab} for |G|={g_ord}"
        return tuple(int(x) for x in out[: out_len.value]), stab, g_ord // stab

    def canon_ns(self, T_XA_YB: np.ndarray, X: int, Y: int, A: int, B: int):
        g_ord = group_order(X, Y, A, B)
        arr = np.ascontiguousarray(T_XA_YB, dtype=np.uint8)
        out = np.zeros(X * A + Y * B, dtype=np.uint32)
        out_len = ctypes.c_int(0)
        stab = int(
            self.sym.canon_general_ns_mask(
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.c_int(X),
                ctypes.c_int(Y),
                ctypes.c_int(A),
                ctypes.c_int(B),
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                ctypes.byref(out_len),
            )
        )
        assert stab > 0 and g_ord % stab == 0, f"Invalid NS stab={stab} for |G|={g_ord}"
        return tuple(int(x) for x in out[: out_len.value]), stab, g_ord // stab

    def build_stabilizer(self, inc: np.ndarray, X: int, Y: int, A: int, B: int, expected_stab: int):
        N = (A**X) * (B**Y)
        M = X * Y * A * B
        arr = np.ascontiguousarray(inc, dtype=np.uint8)
        max_p = max(expected_stab + 16, 64)
        out_v = np.empty((max_p, N), dtype=np.uint16)
        out_pos = np.empty((max_p, M), dtype=np.uint16)
        cnt = int(
            self.sym.build_stabilizer_general(
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.c_int(X),
                ctypes.c_int(Y),
                ctypes.c_int(A),
                ctypes.c_int(B),
                out_v.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                out_pos.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                ctypes.c_int(max_p),
            )
        )
        assert cnt == expected_stab, f"Stabilizer builder mismatch: got {cnt}, expected {expected_stab}"
        return (
            np.ascontiguousarray(out_v[:cnt], dtype=np.uint16),
            np.ascontiguousarray(out_pos[:cnt], dtype=np.uint16),
        )

    def build_ns_stabilizer(self, T_XA_YB: np.ndarray, X: int, Y: int, A: int, B: int, expected_stab: int) -> np.ndarray:
        M = X * Y * A * B
        arr = np.ascontiguousarray(T_XA_YB, dtype=np.uint8)
        max_p = max(expected_stab + 16, 64)
        out_pos = np.empty((max_p, M), dtype=np.uint16)
        cnt = int(
            self.sym.build_ns_stabilizer_general(
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.c_int(X),
                ctypes.c_int(Y),
                ctypes.c_int(A),
                ctypes.c_int(B),
                out_pos.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                ctypes.c_int(max_p),
            )
        )
        assert cnt == expected_stab, f"NS stabilizer builder mismatch: got {cnt}, expected {expected_stab}"
        return np.ascontiguousarray(out_pos[:cnt], dtype=np.uint16)

    def canon_subgroup(self, z: np.ndarray, inv_perms: np.ndarray, N: int):
        n_words = len(z)
        out_best = np.zeros(n_words, dtype=np.uint64)
        stab = int(
            self.sym.canon_under_subgroup_u16(
                z.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                ctypes.c_int(n_words),
                inv_perms.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                ctypes.c_int(inv_perms.shape[0]),
                ctypes.c_int(N),
                out_best.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            )
        )
        return tuple(int(x) for x in out_best), stab

    def filter_stabilizer(self, z: np.ndarray, inv_perms: np.ndarray, N: int) -> np.ndarray:
        n_words = len(z)
        n_perms = inv_perms.shape[0]
        out_idx = np.empty(n_perms, dtype=np.int32)
        cnt = int(
            self.sym.filter_stabilizer_u16(
                z.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                ctypes.c_int(n_words),
                inv_perms.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                ctypes.c_int(n_perms),
                ctypes.c_int(N),
                out_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            )
        )
        return out_idx[:cnt].copy()


# ---------------------------------------------------------------------------------------------
# Exact Quantum Violation Finder: Q(sqrt(2)) 2-qubit first, then rational Cayley seesaw over Q
# ---------------------------------------------------------------------------------------------


def _unpack_cg_to_full_W(X: int, Y: int, A: int, B: int, c: tuple[int, ...]) -> np.ndarray:
    W = np.zeros((X, Y, A, B), dtype=np.float64)
    ptr = 0
    for x in range(X):
        for a in range(A - 1):
            W[x, 0, a, :] += float(c[ptr])
            ptr += 1
    for y in range(Y):
        for b in range(B - 1):
            W[0, y, :, b] += float(c[ptr])
            ptr += 1
    for x in range(X):
        for y in range(Y):
            for a in range(A - 1):
                for b in range(B - 1):
                    W[x, y, a, b] += float(c[ptr])
                    ptr += 1
    return W


def _eval_strategy_float(W: np.ndarray, Psi: np.ndarray, UA: list[np.ndarray], gA: list[list[int]], UB: list[np.ndarray], gB: list[list[int]]) -> float:
    X, Y, A, B = W.shape
    dim = Psi.shape[0]
    val = 0.0
    for x in range(X):
        M_x = UA[x].T @ Psi
        for y in range(Y):
            amps = M_x @ UB[y]
            probs = amps * amps
            for k in range(dim):
                ga = gA[x][k]
                for l in range(dim):
                    val += W[x, y, ga, gB[y][l]] * probs[k, l]
    return float(val)


def _best_setting_proj_d(M_out: list[np.ndarray], dim: int, n_out: int, rng: np.random.Generator) -> tuple[np.ndarray, list[int], float]:
    """Optimize an orthonormal basis U in SO(dim) and outcome assignment grp[0..dim-1] for sum_k u_k^T M[grp[k]] u_k."""
    best_val = -1e30
    best_U = np.eye(dim, dtype=np.float64)
    best_g = [0] * dim

    # 1. Deterministic (all basis vectors assigned to one outcome)
    for o in range(n_out):
        tr = float(np.trace(M_out[o]))
        if tr > best_val:
            best_val = tr
            best_U = np.eye(dim, dtype=np.float64)
            best_g = [o] * dim

    # 2. All 2-outcome projective splits (exact via eigendecomposition of M[o0] - M[o1])
    for o0 in range(n_out):
        for o1 in range(o0 + 1, n_out):
            diff = M_out[o0] - M_out[o1]
            evals, evecs = np.linalg.eigh(diff)
            # Assign eigenvector k to o0 if evals[k] > 0 else o1
            g = [o0 if evals[k] > 0 else o1 for k in range(dim)]
            val = float(np.trace(M_out[o1]) + sum(ev for ev in evals if ev > 0))
            if val > best_val:
                best_val = val
                best_U = evecs.copy()
                best_g = g

    # 3. For dim >= 3 and n_out >= 3: Givens coordinate ascent on multi-outcome partitions
    if dim >= 3 and n_out >= 3:
        cand_groups: list[list[int]] = []
        if dim == 3:
            for comb in itertools.combinations(range(n_out), 3):
                cand_groups.append(list(comb))
        elif dim == 4:
            if n_out >= 4:
                for comb in itertools.combinations(range(n_out), 4):
                    cand_groups.append(list(comb))
            for comb in itertools.combinations(range(n_out), 3):
                cand_groups.append([comb[0], comb[1], comb[2], comb[0]])
                cand_groups.append([comb[0], comb[1], comb[2], comb[1]])
                cand_groups.append([comb[0], comb[1], comb[2], comb[2]])
        for grp in cand_groups:
            Q, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
            for _ in range(15):
                changed = False
                for k in range(dim):
                    for l in range(k + 1, dim):
                        if grp[k] == grp[l]:
                            continue
                        Dmat = M_out[grp[k]] - M_out[grp[l]]
                        uk = Q[:, k]
                        ul = Q[:, l]
                        a = float(uk @ Dmat @ uk)
                        b_v = float(uk @ Dmat @ ul)
                        c_v = float(ul @ Dmat @ ul)
                        # Maximize cos^2(t) a + 2 cos(t) sin(t) b_v + sin^2(t) c_v
                        # = (a+c)/2 + ((a-c)/2) cos(2t) + b_v sin(2t)
                        ang = 0.5 * math.atan2(2.0 * b_v, a - c_v)
                        ct, st = math.cos(ang), math.sin(ang)
                        nuk = ct * uk + st * ul
                        nul = -st * uk + ct * ul
                        if (nuk @ Dmat @ nuk) > a + 1e-12:
                            Q[:, k] = nuk
                            Q[:, l] = nul
                            changed = True
                if not changed:
                    break
            val = sum(float(Q[:, k] @ M_out[grp[k]] @ Q[:, k]) for k in range(dim))
            if val > best_val:
                best_val = val
                best_U = Q
                best_g = grp

    if np.linalg.det(best_U) < 0:
        best_U[:, 0] = -best_U[:, 0]
    return best_U, best_g, best_val


def _unitary_to_cayley_skew(U: np.ndarray) -> np.ndarray:
    """Ensure U in SO(d) has det(I + U) well away from 0 by column-pair sign flips, return S = (I-U)(I+U)^{-1}."""
    d = U.shape[0]
    U = U.copy()
    if np.linalg.det(U) < 0:
        U[:, 0] = -U[:, 0]
    best_U = U
    best_det = abs(float(np.linalg.det(np.eye(d) + U)))
    # Try flipping signs of even-sized subsets of columns (leaves det=+1 and projectors invariant!)
    for r in range(2, d + 1, 2):
        for cols in itertools.combinations(range(d), r):
            Uc = U.copy()
            for col in cols:
                Uc[:, col] = -Uc[:, col]
            det_v = abs(float(np.linalg.det(np.eye(d) + Uc)))
            if det_v > best_det:
                best_det = det_v
                best_U = Uc
    I = np.eye(d, dtype=np.float64)
    S = (I - best_U) @ np.linalg.inv(I + best_U)
    S = 0.5 * (S - S.T)
    return S


def find_exact_quantum_violation_general(
    X: int,
    Y: int,
    A: int,
    B: int,
    c: tuple[int, ...],
    b: int,
    seed: int = 42,
) -> dict[str, object] | None:
    """Certify an exact (zero-float) quantum violation for facet c . p <= b.

    1. Fast exact Q(sqrt(2)) 2-qubit CHSH-family search.
    2. If not violated by fixed Q(sqrt(2)) angles, seesaw optimization in d = 2, 3, 4 followed by
       exact Cayley-transform rationalization over Q and pure-Fraction verification.
    """
    q2 = find_two_qubit_violation_qs2_general(X, Y, A, B, c, b)
    if q2 is not None:
        return q2

    W = _unpack_cg_to_full_W(X, Y, A, B, c)
    rng = np.random.default_rng(seed)

    for dim in (2, 3, 4):
        n_restarts = 24 if dim == 2 else (16 if dim == 3 else 10)
        best_overall = float(b)
        best_tuple = None
        for restart in range(n_restarts):
            if restart == 0:
                Psi = np.eye(dim, dtype=np.float64) / math.sqrt(dim)
            else:
                Psi = rng.normal(size=(dim, dim))
                Psi /= np.linalg.norm(Psi)

            UA = []
            gA = []
            for _ in range(X):
                Q, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
                if np.linalg.det(Q) < 0:
                    Q[:, 0] = -Q[:, 0]
                UA.append(Q)
                gA.append([int(k % A) for k in range(dim)])
            UB = []
            gB = []
            for _ in range(Y):
                Q, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
                if np.linalg.det(Q) < 0:
                    Q[:, 0] = -Q[:, 0]
                UB.append(Q)
                gB.append([int(k % B) for k in range(dim)])

            prev_v = -1e30
            for _it in range(30):
                # Build Bob projectors
                EB = [[np.zeros((dim, dim), dtype=np.float64) for _ in range(B)] for _ in range(Y)]
                for y in range(Y):
                    for l in range(dim):
                        u = UB[y][:, l]
                        EB[y][gB[y][l]] += np.outer(u, u)

                # Update Alice settings
                for x in range(X):
                    M_out = [np.zeros((dim, dim), dtype=np.float64) for _ in range(A)]
                    for y in range(Y):
                        for b_o in range(B):
                            PB = Psi @ EB[y][b_o] @ Psi.T
                            for a_o in range(A):
                                w = W[x, y, a_o, b_o]
                                if w != 0.0:
                                    M_out[a_o] += w * PB
                    UA[x], gA[x], _ = _best_setting_proj_d(M_out, dim, A, rng)

                # Build Alice projectors
                EA = [[np.zeros((dim, dim), dtype=np.float64) for _ in range(A)] for _ in range(X)]
                for x in range(X):
                    for k in range(dim):
                        u = UA[x][:, k]
                        EA[x][gA[x][k]] += np.outer(u, u)

                # Update Bob settings
                for y in range(Y):
                    M_out = [np.zeros((dim, dim), dtype=np.float64) for _ in range(B)]
                    for x in range(X):
                        for a_o in range(A):
                            PA = Psi.T @ EA[x][a_o] @ Psi
                            for b_o in range(B):
                                w = W[x, y, a_o, b_o]
                                if w != 0.0:
                                    M_out[b_o] += w * PA
                    UB[y], gB[y], _ = _best_setting_proj_d(M_out, dim, B, rng)

                # Rebuild Bob projectors and optimize Psi via Bell operator
                EB = [[np.zeros((dim, dim), dtype=np.float64) for _ in range(B)] for _ in range(Y)]
                for y in range(Y):
                    for l in range(dim):
                        u = UB[y][:, l]
                        EB[y][gB[y][l]] += np.outer(u, u)
                B_op = np.zeros((dim * dim, dim * dim), dtype=np.float64)
                for x in range(X):
                    for y in range(Y):
                        for a_o in range(A):
                            for b_o in range(B):
                                w = W[x, y, a_o, b_o]
                                if w != 0.0:
                                    B_op += w * np.kron(EA[x][a_o], EB[y][b_o])
                evals, evecs = np.linalg.eigh(B_op)
                cur_v = float(evals[-1])
                Psi = evecs[:, -1].reshape(dim, dim)
                if cur_v - prev_v < 1e-10:
                    break
                prev_v = cur_v

            if prev_v > best_overall + 1e-7:
                best_overall = prev_v
                best_tuple = (Psi.copy(), [u.copy() for u in UA], [list(g) for g in gA], [u.copy() for u in UB], [list(g) for g in gB])
            if best_overall > b + 0.01:
                break

        if best_tuple is None:
            continue

        Psi, UA, gA, UB, gB = best_tuple
        SA_list = [_unitary_to_cayley_skew(u) for u in UA]
        SB_list = [_unitary_to_cayley_skew(u) for u in UB]
        for max_den, psi_scale in [(8, 12), (20, 40), (60, 120), (200, 500), (1000, 2000)]:
            psi_int = [int(round(float(v) * psi_scale)) for v in Psi.reshape(-1)]
            if all(v == 0 for v in psi_int):
                continue
            g_psi = 0
            for v in psi_int:
                g_psi = math.gcd(g_psi, abs(v))
            if g_psi > 1:
                psi_int = [v // g_psi for v in psi_int]

            a_cay = []
            for S in SA_list:
                row = []
                for i in range(dim):
                    for j in range(i + 1, dim):
                        row.append(str(Fraction(float(S[i, j])).limit_denominator(max_den)))
                a_cay.append(row)
            b_cay = []
            for S in SB_list:
                row = []
                for i in range(dim):
                    for j in range(i + 1, dim):
                        row.append(str(Fraction(float(S[i, j])).limit_denominator(max_den)))
                b_cay.append(row)

            try:
                rep = verify_rational_projective_violation(
                    X, Y, A, B, c, b, dim, psi_int, a_cay, b_cay, gA, gB
                )
            except Exception:
                continue
            if rep["violated"]:
                return rep

    return None


# ---------------------------------------------------------------------------------------------
# Polyhedral helpers & Recursive No-Signalling-Bypass ADM
# ---------------------------------------------------------------------------------------------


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


def restrict_inv_perms_u16(inv_perms: np.ndarray, sat_idx: np.ndarray) -> np.ndarray:
    N = inv_perms.shape[1]
    g2l = np.full(N, 65535, dtype=np.uint16)
    for loc_i, glob_i in enumerate(sat_idx):
        g2l[int(glob_i)] = loc_i
    local_perms = g2l[inv_perms[:, sat_idx]]
    assert np.all(local_perms < len(sat_idx))
    return np.ascontiguousarray(local_perms, dtype=np.uint16)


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


def valid_positivity_facets(
    eng: ExactEngineGeneral,
    V_face: np.ndarray,
    A_pos_face: np.ndarray,
    b_pos_face: np.ndarray,
    H_v: np.ndarray,
):
    m_f, dim_f = V_face.shape
    n_words = max(1, (m_f + 63) >> 6)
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
        rk, rs = eng.canon_subgroup(inc_to_z(inc, n_words), H_v, m_f)
        if rk in checked_keys:
            continue
        checked_keys.add(rk)
        diffs = V_face[sat[1:]] - V_face[sat[0]]
        if exact_rank_q(diffs.tolist()) != dim_f - 1:
            continue
        orbits[rk] = (tuple(int(x) for x in row), rhs, inc, rs)
    return list(orbits.values())


def expand_polytope_adm_mod_H(
    eng: ExactEngineGeneral,
    V_pts: np.ndarray,
    H_v: np.ndarray,
    seed_facets: list | None = None,
    depth: int = 1,
    direct_dd_time: float = 3.0,
    direct_dd_max_rays: int = 50000,
    deadline: float | None = None,
    skip_initial_dd: bool = False,
):
    """Exact recursive Balinski ADM for any full-dimensional polytope conv(V_pts) modulo H_v."""
    if deadline is not None and time.time() > deadline:
        raise TimeoutError("Deadline exceeded inside expand_polytope_adm_mod_H")
    m_f, dim_f = V_pts.shape
    n_sym = H_v.shape[0]
    n_words = max(1, (m_f + 63) >> 6)

    if not skip_initial_dd:
        tlim = direct_dd_time if n_sym >= 4 else max(direct_dd_time * 10.0, 60.0)
        if deadline is not None:
            tlim = min(tlim, max(0.5, deadline - time.time()))
        cap = direct_dd_max_rays if n_sym >= 4 else max(direct_dd_max_rays * 4, 250000)
        st, rcs, rbs, rzs, peak = eng.dd_facets_of_points(V_pts, max_rays=cap, time_limit=tlim)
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

    known = {}
    queue = []

    def reg(rc: tuple[int, ...], rb: int, inc_f: np.ndarray):
        rk, rs = eng.canon_subgroup(inc_to_z(inc_f, n_words), H_v, m_f)
        if rk not in known:
            known[rk] = (rc, rb, inc_f, rs)
            queue.append(rk)
            return True
        return False

    if seed_facets:
        for rc, rb, inc_f, _ in seed_facets:
            reg(rc, rb, inc_f)

    if not known:
        cent_num = V_pts.sum(axis=0)
        cent_den = m_f
        cent_f = cent_num / cent_den
        U_f = V_pts.astype(np.float64) - cent_f
        b_ub_f = np.ones(m_f, dtype=np.float64)
        bounds_f = [(None, None)] * dim_f
        rng = np.random.default_rng(31415 + depth * 101 + m_f)
        best_cert = None
        best_nsat = m_f + 1
        found_cnt = 0
        for _ in range(80):
            obj = rng.normal(size=dim_f)
            res = linprog(-obj, A_ub=U_f, b_ub=b_ub_f, bounds=bounds_f, method="highs-ds")
            if res.success:
                cand = certify_facet_from_approx(V_pts, res.x, cent_num, cent_den)
                if cand is not None:
                    found_cnt += 1
                    ns_c = int(cand[2].sum())
                    if ns_c < best_nsat:
                        best_nsat = ns_c
                        best_cert = cand
                    if best_nsat <= dim_f + 2 or found_cnt >= 6:
                        break
        assert best_cert is not None, f"Failed to seed initial facet in expand_polytope_adm_mod_H (m={m_f}, d={dim_f})"
        reg(*best_cert)

    V_list = V_pts.tolist()
    sub_depth_used = depth
    while queue:
        if deadline is not None and time.time() > deadline:
            raise TimeoutError("Deadline exceeded inside expand_polytope_adm_mod_H queue")
        queue.sort(key=lambda k: int(known[k][2].sum()))
        rk = queue.pop(0)
        rc, rb, inc_f, rs = known[rk]
        sat_idx = np.flatnonzero(inc_f)
        j_drop = next((j for j in range(dim_f) if abs(rc[j]) == 1), None)
        if j_drop is None:
            j_drop = next(j for j in range(dim_f) if rc[j] != 0)
        r_cols = [col for col in range(dim_f) if col != j_drop]
        V_r = V_pts[sat_idx][:, r_cols]
        keep_t = eng.filter_stabilizer(inc_to_z(inc_f, n_words), H_v, m_f)
        assert len(keep_t) == rs
        H_r = restrict_inv_perms_u16(np.ascontiguousarray(H_v[keep_t], dtype=np.uint16), sat_idx)
        sub_orbits, sub_stats = expand_polytope_adm_mod_H(
            eng,
            V_r,
            H_r,
            seed_facets=None,
            depth=depth + 1,
            direct_dd_time=direct_dd_time,
            direct_dd_max_rays=direct_dd_max_rays,
            deadline=deadline,
        )
        sub_depth_used = max(sub_depth_used, int(sub_stats.get("max_depth", depth + 1)))
        for s_rc, s_rb, _, _ in sub_orbits:
            nrc, nrb, ninc_l = exact_rotate_from_ridge_ineq(V_list, rc, rb, inc_f.tolist(), s_rc, s_rb, j_drop)
            reg(nrc, nrb, np.array(ninc_l, dtype=np.int8))

    tot_facets = sum(n_sym // v[3] for v in known.values())
    return list(known.values()), {
        "method": f"balinski_adm_d{depth}",
        "max_depth": int(sub_depth_used),
        "n_orbits": int(len(known)),
        "total_facets": int(tot_facets),
    }


def _uniform_scaled_cg(X: int, Y: int, A: int, B: int) -> list[int]:
    """Return A*B * p_unif in CG coordinates (all exact ints: B on Alice, A on Bob, 1 on joints)."""
    vec: list[int] = []
    for _ in range(X * (A - 1)):
        vec.append(B)
    for _ in range(Y * (B - 1)):
        vec.append(A)
    for _ in range(X * Y * (A - 1) * (B - 1)):
        vec.append(1)
    return vec


def enumerate_ns_tangent_rays_modulo_H(
    eng: ExactEngineGeneral,
    X: int,
    Y: int,
    A: int,
    B: int,
    A_act: np.ndarray,
    p_num: tuple[int, ...],
    p_den: int,
    H_act: np.ndarray,
    deadline: float | None = None,
):
    """Exact polarity Cone-ADM: enumerate all H_act-orbits of extreme rays of {d : A_act d >= 0}.

    Uses the exact H-invariant interior ray d0 = p_den * (A*B * p_unif) - (A*B) * p_num,
    which satisfies A_act[k] . d0 == p_den > 0 for every active row k.
    Returns (rep_rays_i64, rep_big_rays, total_exact_edges).
    """
    m, D = A_act.shape
    p_unif_ab = _uniform_scaled_cg(X, Y, A, B)
    AB = A * B
    d0 = [p_den * p_unif_ab[j] - AB * p_num[j] for j in range(D)]
    # Exact check: A_act[k] . d0 == p_den for all k
    for k in range(m):
        dot = sum(int(A_act[k, j]) * d0[j] for j in range(D))
        assert dot == p_den, f"Interior ray identity failed: {dot} != {p_den}"

    j_drop = next(j for j in range(D) if d0[j] != 0)
    cols = [col for col in range(D) if col != j_drop]
    U = np.ascontiguousarray(A_act[:, cols], dtype=np.int64)

    orbits, stats = expand_polytope_adm_mod_H(
        eng,
        U,
        H_act,
        seed_facets=None,
        depth=1,
        direct_dd_time=3.0,
        direct_dd_max_rays=50000,
        deadline=deadline,
    )
    n_sym = H_act.shape[0]
    total_edges = 0
    rays_i64_list = []
    big_rays: list[tuple[int, ...]] = []
    for c_sub, b_sub, inc_f, stab_r in orbits:
        assert n_sym % stab_r == 0
        total_edges += n_sym // stab_r
        # Lift (c_sub, b_sub) -> r_raw = b_sub * d0 - p_den * c_sub_padded
        c_pad = [0] * D
        ptr = 0
        for j in range(D):
            if j != j_drop:
                c_pad[j] = int(c_sub[ptr])
                ptr += 1
        r_raw = [int(b_sub) * d0[j] - p_den * c_pad[j] for j in range(D)]
        g = 0
        for x in r_raw:
            g = math.gcd(g, abs(x))
        assert g > 0
        r_prim = tuple(x // g for x in r_raw)
        if max(abs(x) for x in r_prim) < (1 << 50):
            rays_i64_list.append(r_prim)
        else:
            big_rays.append(r_prim)
    rays_i64 = (
        np.ascontiguousarray(np.array(rays_i64_list, dtype=np.int64))
        if rays_i64_list
        else np.empty((0, D), dtype=np.int64)
    )
    return rays_i64, big_rays, total_edges, stats


def prove_ns_vertices_complete(
    eng: ExactEngineGeneral,
    X: int,
    Y: int,
    A: int,
    B: int,
    tangent_max_rays: int = 400000,
    tangent_time_limit: float = 120.0,
    deadline: float | None = None,
):
    t0 = time.time()
    V_list, _, D = build_scenario(X, Y, A, B)
    V = np.array(V_list, dtype=np.int64)
    A_pos_l, b_pos_l, pos_coords = build_positivity_ineqs(X, Y, A, B)
    A_pos = np.array(A_pos_l, dtype=np.int64)
    b_pos = np.array(b_pos_l, dtype=np.int64)
    M = len(A_pos)
    pos_to_flat = np.array([(x * A + a) * (Y * B) + (y * B + b) for (x, y, a, b) in pos_coords], dtype=np.int32)

    def mask_to_key(zm: np.ndarray):
        T = np.zeros(X * A * Y * B, dtype=np.uint8)
        T[pos_to_flat[zm.astype(bool)]] = 1
        return eng.canon_ns(T, X, Y, A, B)

    p0_num = tuple(int(x) for x in V[0])
    z0 = (b_pos - A_pos @ V[0] == 0).astype(np.int8)
    k0, s0, o0 = mask_to_key(z0)
    known_ns = {k0: (p0_num, 1, z0, s0, o0)}
    queue = [k0]
    edge_counts = {}

    while queue:
        if deadline is not None and time.time() > deadline:
            return None, {
                "status": "timeout_ns",
                "orbits_discovered": len(known_ns),
                "orbits_expanded": len(edge_counts),
                "elapsed_sec_int": int(round(time.time() - t0)),
            }
        key = queue.pop(0)
        p_num, p_den, z_mask, stab, orb = known_ns[key]
        act_idx = np.flatnonzero(z_mask)
        t_lim_fast = 3.0 if stab >= 4 else tangent_time_limit
        cap_fast = 40000 if stab >= 4 else tangent_max_rays
        if deadline is not None:
            t_lim_fast = min(t_lim_fast, max(1.0, deadline - time.time()))
        st, rays_i64, big_rays, peak = eng.exact_tangent_rays_cone(
            -A_pos[act_idx], max_rays=cap_fast, time_limit=t_lim_fast
        )
        if st == 0:
            edge_counts[key] = int(len(rays_i64) + len(big_rays))
        elif stab >= 4:
            T_w = np.zeros(X * A * Y * B, dtype=np.uint8)
            T_w[pos_to_flat[z_mask.astype(bool)]] = 1
            H_pos_full = eng.build_ns_stabilizer(T_w, X, Y, A, B, stab)
            H_act = restrict_inv_perms_u16(H_pos_full, act_idx)
            try:
                rays_i64, big_rays, total_edges, cstats = enumerate_ns_tangent_rays_modulo_H(
                    eng, X, Y, A, B, -A_pos[act_idx], p_num, p_den, H_act, deadline=deadline
                )
            except TimeoutError:
                return None, {
                    "status": "timeout_ns_cone_adm",
                    "denom": int(p_den),
                    "active_pos": int(len(act_idx)),
                    "dim_D": D,
                    "stab": int(stab),
                    "orbits_discovered": len(known_ns),
                    "orbits_expanded": len(edge_counts),
                    "elapsed_sec_int": int(round(time.time() - t0)),
                }
            edge_counts[key] = int(total_edges)
            print(
                f"    [NS cone-ADM] denom={p_den}, act={len(act_idx)}, |H|={stab:,} -> "
                f"{len(rays_i64)+len(big_rays)} ray orbits, {total_edges:,} edges ({cstats['method']})",
                flush=True,
            )
        else:
            return None, {
                "status": f"tangent_dd_failed_st_{st}",
                "denom": int(p_den),
                "active_pos": int(len(act_idx)),
                "dim_D": D,
                "peak_rays": int(peak),
                "orbits_discovered": len(known_ns),
                "orbits_expanded": len(edge_counts),
                "elapsed_sec_int": int(round(time.time() - t0)),
            }
        g_ord = group_order(X, Y, A, B)
        # Compute exact slacks (use Python arbitrary-precision if p_den/p_num large)
        slacks_py = [
            int(b_pos[j]) * p_den - sum(int(A_pos[j, col]) * p_num[col] for col in range(D))
            for j in range(M)
        ]
        fallback_rays: list[tuple[int, ...]] = list(big_rays)
        if len(rays_i64) > 0 and max(abs(x) for x in slacks_py) < (1 << 58):
            slacks_arr = np.array(slacks_py, dtype=np.int64)
            out_keys, out_stabs, out_bs, out_bu, out_fb = eng.batch_shoot_ns_global(
                rays_i64, A_pos, slacks_arr, z_mask, pos_to_flat, X, Y, A, B
            )
            for r_idx in range(len(rays_i64)):
                if out_fb[r_idx]:
                    fallback_rays.append(tuple(int(x) for x in rays_i64[r_idx]))
                    continue
                nk = tuple(int(x) for x in out_keys[r_idx])
                if nk in known_ns:
                    continue
                bs = int(out_bs[r_idx])
                bu = int(out_bu[r_idx])
                lam = Fraction(bs, p_den * bu)
                lnum, lden = lam.numerator, lam.denominator
                nden = p_den * lden
                d_row = rays_i64[r_idx]
                nnum_raw = [p_num[col] * lden + p_den * lnum * int(d_row[col]) for col in range(D)]
                g = nden
                for x in nnum_raw:
                    g = math.gcd(g, abs(x))
                nden //= g
                nnum = tuple(x // g for x in nnum_raw)
                nslacks = [
                    int(b_pos[j]) * nden - sum(int(A_pos[j, col]) * nnum[col] for col in range(D))
                    for j in range(M)
                ]
                assert min(nslacks) == 0
                nz = np.array([1 if v == 0 else 0 for v in nslacks], dtype=np.int8)
                ns = int(out_stabs[r_idx])
                assert ns > 0 and g_ord % ns == 0
                known_ns[nk] = (nnum, nden, nz, ns, g_ord // ns)
                queue.append(nk)
        else:
            fallback_rays.extend(tuple(int(x) for x in row) for row in rays_i64)

        for d_vec in fallback_rays:
            best_lam = None
            for j in range(M):
                dj = sum(int(A_pos[j, col]) * d_vec[col] for col in range(D))
                if z_mask[j]:
                    assert dj <= 0
                    continue
                if dj > 0:
                    lam = Fraction(slacks_py[j], p_den * dj)
                    if best_lam is None or lam < best_lam:
                        best_lam = lam
            assert best_lam is not None and best_lam > 0
            lnum, lden = best_lam.numerator, best_lam.denominator
            nden = p_den * lden
            nnum_raw = [p_num[col] * lden + p_den * lnum * d_vec[col] for col in range(D)]
            g = nden
            for x in nnum_raw:
                g = math.gcd(g, abs(x))
            nden //= g
            nnum = tuple(x // g for x in nnum_raw)
            nslacks = [
                int(b_pos[j]) * nden - sum(int(A_pos[j, col]) * nnum[col] for col in range(D))
                for j in range(M)
            ]
            assert min(nslacks) == 0
            nz = np.array([1 if v == 0 else 0 for v in nslacks], dtype=np.int8)
            nk, ns, no = mask_to_key(nz)
            if nk not in known_ns:
                known_ns[nk] = (nnum, nden, nz, ns, no)
                queue.append(nk)

    out = []
    for k, (pn, pd, zm, st, ob) in sorted(known_ns.items(), key=lambda kv: (kv[1][1], -kv[1][3], kv[0])):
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
    return out, {"status": "complete", "elapsed_sec_int": int(round(time.time() - t0))}


def _exact_barycentric_inv(V_face: np.ndarray) -> tuple[list[int], list[list[int]], int]:
    """Select dim+1 affinely independent rows of V_face and compute exact integer B_inv_num, B_inv_den > 0
    such that B_inv_num @ B == B_inv_den * I, where B has rows [V_face[basis_idx[k]], -1].
    """
    m_f, dim_f = V_face.shape
    d1 = dim_f + 1
    chosen: list[int] = []
    basis_f: list[np.ndarray] = []
    for i in range(m_f):
        row = np.append(V_face[i].astype(np.float64), -1.0)
        if not basis_f:
            basis_f.append(row)
            chosen.append(i)
        else:
            M = np.vstack(basis_f + [row])
            if np.linalg.matrix_rank(M, tol=1e-9) > len(basis_f):
                basis_f.append(row)
                chosen.append(i)
                if len(chosen) == d1:
                    break
    assert len(chosen) == d1
    # Exact Gauss-Jordan inversion over Q
    A = [
        [Fraction(int(x)) for x in V_face[chosen[i]]]
        + [Fraction(-1)]
        + [Fraction(1 if i == j else 0) for j in range(d1)]
        for i in range(d1)
    ]
    for col in range(d1):
        piv = next(i for i in range(col, d1) if A[i][col] != 0)
        if piv != col:
            A[col], A[piv] = A[piv], A[col]
        pv = A[col][col]
        A[col] = [x / pv for x in A[col]]
        for i in range(d1):
            if i != col and A[i][col] != 0:
                fac = A[i][col]
                A[i] = [A[i][j] - fac * A[col][j] for j in range(2 * d1)]
    inv_q = [row[d1:] for row in A]
    lcm_den = 1
    for row in inv_q:
        for x in row:
            lcm_den = math.lcm(lcm_den, x.denominator)
    inv_num = [[int(x * lcm_den) for x in row] for row in inv_q]
    return chosen, inv_num, lcm_den


def expand_face_ns_bypass(
    eng: ExactEngineGeneral,
    V_face: np.ndarray,
    A_pos_face: np.ndarray,
    b_pos_face: np.ndarray,
    H_v: np.ndarray,
    H_pos: np.ndarray,
    depth: int = 1,
    direct_dd_time: float = 6.0,
    direct_dd_max_rays: int = 120000,
    deadline: float | None = None,
    skip_initial_dd: bool = False,
):
    if deadline is not None and time.time() > deadline:
        raise TimeoutError("Deadline exceeded inside expand_face_ns_bypass")

    m_f, dim_f = V_face.shape
    n_sym = H_v.shape[0]
    M = len(A_pos_face)
    n_words_v = max(1, (m_f + 63) >> 6)
    n_words_pos = max(1, (M + 63) >> 6)

    if not skip_initial_dd:
        if n_sym >= 8:
            if m_f <= 90 and n_sym <= 24:
                tlim = max(direct_dd_time, 15.0)
                cap = max(direct_dd_max_rays, 250000)
            elif m_f <= 86:
                tlim = max(direct_dd_time, 12.0)
                cap = max(direct_dd_max_rays, 200000)
            else:
                tlim = direct_dd_time if depth == 1 else min(direct_dd_time, 3.0)
                cap = direct_dd_max_rays if depth == 1 else min(direct_dd_max_rays, 60000)
        else:
            tlim = max(direct_dd_time * 4.0, 60.0)
            cap = max(direct_dd_max_rays * 2, 350000)
        if deadline is not None:
            tlim = min(tlim, max(0.5, deadline - time.time()))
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

    t_ns0 = time.time()
    nonzero_pos = np.array([any(int(x) != 0 for x in A_pos_face[i]) for i in range(M)], dtype=bool)
    pos_zero_nz = _exact_pos_zero_matrix(A_pos_face[nonzero_pos], b_pos_face[nonzero_pos], V_face)
    A_pos_is_i64 = (A_pos_face.dtype == np.int64 and b_pos_face.dtype == np.int64)
    A_pos_max_abs = _arr_max_abs_i64(A_pos_face) if (A_pos_is_i64 and M > 0) else 0
    b_pos_max_abs = _arr_max_abs_i64(b_pos_face) if (A_pos_is_i64 and M > 0) else 0

    def exact_slacks_i64_or_py(pn: tuple[int, ...], pd: int):
        # Exact int64 bound check: |b_pos|*pd + dim_f * |A_pos| * max|pn| < 2^58
        max_pn = max((abs(x) for x in pn), default=0)
        if A_pos_is_i64 and abs(pd) < (1 << 58) and b_pos_max_abs * abs(pd) + dim_f * A_pos_max_abs * max_pn < (1 << 58):
            arr = b_pos_face * np.int64(pd) - A_pos_face @ np.array(pn, dtype=np.int64)
            return arr, None
        s_py = [
            int(b_pos_face[j]) * pd - sum(int(A_pos_face[j, col]) * pn[col] for col in range(dim_f))
            for j in range(M)
        ]
        return None, s_py

    local_set = {tuple(int(x) for x in V_face[i]) for i in range(m_f)}
    p0_num = tuple(int(x) for x in V_face[0])
    z0_arr, z0_py = exact_slacks_i64_or_py(p0_num, 1)
    if z0_arr is not None:
        z0_mask = ((z0_arr == 0) & nonzero_pos).astype(np.int8)
    else:
        z0_mask = np.array([1 if (nonzero_pos[j] and z0_py[j] == 0) else 0 for j in range(M)], dtype=np.int8)
    k0, s0 = eng.canon_subgroup(inc_to_z(z0_mask, n_words_pos), H_pos, M)
    ns_known = {k0: (p0_num, 1, z0_mask, s0, True)}
    ns_queue = [k0]

    while ns_queue:
        if deadline is not None and time.time() > deadline:
            raise TimeoutError("Deadline exceeded during NS_face enumeration")
        key = ns_queue.pop(0)
        p_num, p_den, z_mask, stab_w, _ = ns_known[key]
        act_idx = np.flatnonzero(z_mask)
        t_lim = 60.0 if deadline is None else min(60.0, max(1.0, deadline - time.time()))
        st_t, rays_i64, big_rays, peak_t = eng.exact_tangent_rays_cone(-A_pos_face[act_idx], max_rays=250000, time_limit=t_lim)
        if st_t != 0:
            raise RuntimeError(
                f"NS_face tangent DD failed at depth={depth}: st={st_t}, m={len(act_idx)}, d={dim_f}, peak={peak_t}"
            )
        slacks_arr, slacks_py = exact_slacks_i64_or_py(p_num, p_den)
        fallback_rays: list[tuple[int, ...]] = list(big_rays)
        if len(rays_i64) > 0 and slacks_arr is not None:
            out_keys, out_stabs, out_bs, out_bu, out_fb = eng.batch_shoot_ns_face(
                rays_i64, A_pos_face, slacks_arr, nonzero_pos, z_mask, H_pos, n_words_pos
            )
            for r_idx in range(len(rays_i64)):
                if out_fb[r_idx]:
                    fallback_rays.append(tuple(int(x) for x in rays_i64[r_idx]))
                    continue
                nk = tuple(int(x) for x in out_keys[r_idx])
                if nk in ns_known:
                    continue
                bs = int(out_bs[r_idx])
                bu = int(out_bu[r_idx])
                lam = Fraction(bs, p_den * bu)
                lnum, lden = lam.numerator, lam.denominator
                nden = p_den * lden
                d_row = rays_i64[r_idx]
                nnum_raw = [p_num[col] * lden + p_den * lnum * int(d_row[col]) for col in range(dim_f)]
                g = nden
                for x in nnum_raw:
                    g = math.gcd(g, abs(x))
                nden //= g
                nnum = tuple(x // g for x in nnum_raw)
                ns_arr, ns_py = exact_slacks_i64_or_py(nnum, nden)
                if ns_arr is not None:
                    assert int(ns_arr[nonzero_pos].min()) == 0
                    nz_mask = ((ns_arr == 0) & nonzero_pos).astype(np.int8)
                else:
                    assert min(ns_py[j] for j in range(M) if nonzero_pos[j]) == 0
                    nz_mask = np.array([1 if (nonzero_pos[j] and ns_py[j] == 0) else 0 for j in range(M)], dtype=np.int8)
                ns = int(out_stabs[r_idx])
                n_loc = (nden == 1 and nnum in local_set)
                ns_known[nk] = (nnum, nden, nz_mask, ns, n_loc)
                ns_queue.append(nk)
        else:
            fallback_rays.extend(tuple(int(x) for x in row) for row in rays_i64)

        if fallback_rays and slacks_py is None:
            slacks_py = [int(x) for x in slacks_arr]
        for d_vec in fallback_rays:
            best_lam = None
            for j in range(M):
                if not nonzero_pos[j]:
                    continue
                dj = sum(int(A_pos_face[j, col]) * d_vec[col] for col in range(dim_f))
                if z_mask[j]:
                    assert dj <= 0
                    continue
                if dj > 0:
                    lam = Fraction(slacks_py[j], p_den * dj)
                    if best_lam is None or lam < best_lam:
                        best_lam = lam
            assert best_lam is not None and best_lam > 0
            lnum, lden = best_lam.numerator, best_lam.denominator
            nden = p_den * lden
            nnum_raw = [p_num[col] * lden + p_den * lnum * d_vec[col] for col in range(dim_f)]
            g = nden
            for x in nnum_raw:
                g = math.gcd(g, abs(x))
            nden //= g
            nnum = tuple(x // g for x in nnum_raw)
            ns_arr, ns_py = exact_slacks_i64_or_py(nnum, nden)
            if ns_arr is not None:
                assert int(ns_arr[nonzero_pos].min()) == 0
                nz_mask = ((ns_arr == 0) & nonzero_pos).astype(np.int8)
            else:
                assert min(ns_py[j] for j in range(M) if nonzero_pos[j]) == 0
                nz_mask = np.array([1 if (nonzero_pos[j] and ns_py[j] == 0) else 0 for j in range(M)], dtype=np.int8)
            nk, ns = eng.canon_subgroup(inc_to_z(nz_mask, n_words_pos), H_pos, M)
            if nk not in ns_known:
                n_loc = (nden == 1 and nnum in local_set)
                ns_known[nk] = (nnum, nden, nz_mask, ns, n_loc)
                ns_queue.append(nk)

    nonlocal_ns = [v for v in ns_known.values() if not v[4]]
    tot_ns_verts = sum(n_sym // v[3] for v in ns_known.values())
    tot_ns_loc = sum(n_sym // v[3] for v in ns_known.values() if v[4])
    assert tot_ns_loc == m_f, f"NS_face local count mismatch: {tot_ns_loc} vs {m_f}"
    if depth == 1:
        print(
            f"    [ns_bypass_d1] |V|={m_f}, dim={dim_f}, |H|={n_sym}: NS_face complete in {time.time()-t_ns0:.1f}s "
            f"({len(ns_known)} orbits, {len(nonlocal_ns)} nonlocal, {tot_ns_verts:,} verts)",
            flush=True,
        )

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
        sat_i = np.flatnonzero(inc_f)
        if bool(np.any(np.all(pos_zero_nz[:, sat_i], axis=1))):
            return False, True
        rk, rs = eng.canon_subgroup(inc_to_z(inc_f, n_words_v), H_v, m_f)
        if rk not in known_nonpos:
            known_nonpos[rk] = (rc, rb, inc_f, rs)
            queue_r.append(rk)
            return True, False
        return False, False

    max_r_verts = 0
    sub_depth_used = depth
    V_face_list = V_face.tolist()
    n_r_done = 0

    def drain_queue_r():
        nonlocal max_r_verts, sub_depth_used, n_r_done
        while queue_r:
            if deadline is not None and time.time() > deadline:
                raise TimeoutError("Deadline exceeded during ridge queue expansion")
            queue_r.sort(key=lambda k: int(known_nonpos[k][2].sum()))
            rk = queue_r.pop(0)
            rc, rb, inc_f, rs = known_nonpos[rk]
            r_sat_idx = np.flatnonzero(inc_f)
            if len(r_sat_idx) > max_r_verts:
                max_r_verts = len(r_sat_idx)
            tr0 = time.time()
            rj_drop = next((j for j in range(dim_f) if abs(rc[j]) == 1), None)
            if rj_drop is None:
                rj_drop = next(j for j in range(dim_f) if rc[j] != 0)
            r_cols = [col for col in range(dim_f) if col != rj_drop]
            V_r = V_face[r_sat_idx][:, r_cols]
            A_pos_r, b_pos_r = substitute_hyperplane_exact(A_pos_face, b_pos_face, rc, rb, rj_drop)

            keep_t = eng.filter_stabilizer(inc_to_z(inc_f, n_words_v), H_v, m_f)
            assert len(keep_t) == rs
            H_r_v = restrict_inv_perms_u16(np.ascontiguousarray(H_v[keep_t], dtype=np.uint16), r_sat_idx)
            H_r_pos = np.ascontiguousarray(H_pos[keep_t], dtype=np.uint16)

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
                deadline=deadline,
            )
            sub_depth_used = max(sub_depth_used, int(sub_stats.get("max_depth", depth + 1)))
            for s_rc, s_rb, _, _ in sub_orbits:
                nrc, nrb, ninc_list = exact_rotate_from_ridge_ineq(
                    V_face_list, rc, rb, inc_f.tolist(), s_rc, s_rb, rj_drop
                )
                register_face_facet(nrc, nrb, np.array(ninc_list, dtype=np.int8))
            n_r_done += 1
            dt_r = time.time() - tr0
            if depth == 1 and (dt_r >= 5.0 or n_r_done % 100 == 0):
                print(
                    f"      [d1 ridge #{n_r_done}] |V_r|={len(r_sat_idx)}, |H_r|={rs}, "
                    f"method={sub_stats.get('method')}, dt={dt_r:.1f}s, nonpos={len(known_nonpos)}, q_r={len(queue_r)}",
                    flush=True,
                )

    # Exact barycentric H-orbit violation verifier:
    # B_inv_den * (rc_h . p_num - rb_h * p_den) == - sum_k w_num[k] * s_f[h[basis_idx[k]]]
    basis_idx, B_inv_num, _ = _exact_barycentric_inv(V_face)
    d1 = dim_f + 1
    H_basis = np.ascontiguousarray(H_v[:, basis_idx], dtype=np.int64)  # (n_sym, d1)
    # Precompute exact integer barycentric weights w_num for every nonlocal NS_face orbit
    # Note: w_num = [p_num, -p_den] @ B_inv_num
    B_inv_f = np.array(B_inv_num, dtype=np.float64)
    uncert_indices = list(range(len(nonlocal_ns)))
    W_num_cache: list[list[int] | None] = [None] * len(nonlocal_ns)
    if nonlocal_ns:
        P_ext_f = np.empty((len(nonlocal_ns), d1), dtype=np.float64)
        for idx, (pn, pd, _, _, _) in enumerate(nonlocal_ns):
            for j in range(dim_f):
                P_ext_f[idx, j] = float(pn[j])
            P_ext_f[idx, dim_f] = -float(pd)
        W_all_f = P_ext_f @ B_inv_f  # (n_nonlocal, d1)
    else:
        W_all_f = np.empty((0, d1), dtype=np.float64)

    def get_w_num(idx: int) -> list[int]:
        w = W_num_cache[idx]
        if w is None:
            pn, pd, _, _, _ = nonlocal_ns[idx]
            p_ext = list(pn) + [-pd]
            w = [sum(p_ext[r] * B_inv_num[r][c] for r in range(d1)) for c in range(d1)]
            W_num_cache[idx] = w
        return w

    checked_facet_keys: set = set()
    n_lp_seeds = 0

    def filter_certified_by_known():
        nonlocal uncert_indices
        if not uncert_indices:
            return
        new_keys = [k for k in known_nonpos if k not in checked_facet_keys]
        if not new_keys:
            return
        for fk in new_keys:
            checked_facet_keys.add(fk)
            if not uncert_indices:
                break
            rc_ex, rb_ex, _, _ = known_nonpos[fk]
            s_f_py = [rb_ex - sum(rc_ex[j] * V_face_list[i][j] for j in range(dim_f)) for i in range(m_f)]
            s_f_f = np.array(s_f_py, dtype=np.float64)
            S_h_f = s_f_f[H_basis]  # (n_sym, d1)
            # Deduplicate identical rows of S_h_f for speed when |H| is large
            W_sub = W_all_f[uncert_indices]  # (n_unc, d1)
            dots = W_sub @ S_h_f.T  # (n_unc, n_sym)
            min_vals = dots.min(axis=1)
            min_h = dots.argmin(axis=1)
            still_uncert: list[int] = []
            for local_i, orig_idx in enumerate(uncert_indices):
                if min_vals[local_i] < -1e-6:
                    hb = int(min_h[local_i])
                    wn = get_w_num(orig_idx)
                    exact_dot = sum(wn[k] * s_f_py[int(H_basis[hb, k])] for k in range(d1))
                    if exact_dot < 0:
                        continue  # 100% exact integer proof that h(f) strictly violates p!
                still_uncert.append(orig_idx)
            uncert_indices = still_uncert

    while uncert_indices:
        if deadline is not None and time.time() > deadline:
            raise TimeoutError("Deadline exceeded during NS_face seeding")
        idx0 = uncert_indices[0]
        p_num, p_den, _, _, _ = nonlocal_ns[idx0]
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
        n_lp_seeds += 1
        _, is_pos = register_face_facet(*cert)
        assert not is_pos
        uncert_indices.pop(0)
        # Expand the entire connected component of this facet FIRST, then batch-certify all remaining NS_face vertices!
        drain_queue_r()
        filter_certified_by_known()

    if depth == 1:
        print(
            f"    [ns_bypass_d1] |V|={m_f}, |H|={n_sym} DONE: lp_seeds={n_lp_seeds}, "
            f"nonpos_orbits={len(known_nonpos)}, max_depth={sub_depth_used}",
            flush=True,
        )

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


def classify_family_name(X: int, Y: int, A: int, B: int, sig: tuple[tuple[int, ...], tuple[int, ...]]) -> str:
    pa, pb = sig
    active_a = tuple(e for e in pa if e > 1)
    active_b = tuple(e for e in pb if e > 1)
    if active_a == (2,) and active_b == (2,):
        return "positivity"
    if active_a == (2, 2) and active_b == (2, 2):
        return "CHSH"
    if active_a == (2, 2, 2) and active_b == (2, 2, 2):
        return "I_3322"
    if active_a == (3, 3) and active_b == (3, 3):
        return "I_2233"
    if len(active_a) == X and len(active_b) == Y and all(e == A for e in active_a) and all(e == B for e in active_b):
        return f"full_{X}{Y}{A}{B}"
    return f"lift_{list(active_a)}x{list(active_b)}"


def prove_scenario(
    eng: ExactEngineGeneral,
    X: int,
    Y: int,
    A: int,
    B: int,
    direct_threshold: int = 100,
    time_limit: float | None = None,
    max_classes: int | None = None,
    ns_only: bool = False,
    skip_quantum: bool = False,
) -> dict:
    t0 = time.time()
    deadline = (t0 + time_limit) if time_limit is not None else None
    V_list, _, D = build_scenario(X, Y, A, B)
    V = np.array(V_list, dtype=np.int64)
    N = len(V)
    g_ord = group_order(X, Y, A, B)
    A_pos_l, b_pos_l, _ = build_positivity_ineqs(X, Y, A, B)
    A_pos = np.array(A_pos_l, dtype=np.int64)
    b_pos = np.array(b_pos_l, dtype=np.int64)

    print(
        f"[({X},{Y},{A},{B})] Starting: D={D}, |V|={N}, M={len(A_pos)}, |G|={g_ord:,}",
        flush=True,
    )

    # 1. Exact NS extreme vertex classification
    ns_orbits, ns_diag = prove_ns_vertices_complete(eng, X, Y, A, B, deadline=deadline)
    if ns_orbits is None:
        print(f"[({X},{Y},{A},{B})] NS incomplete: {ns_diag}", flush=True)
        return {
            "scenario": [X, Y, A, B],
            "dimension_D": D,
            "n_vertices": N,
            "group_order": g_ord,
            "complete": False,
            "diagnostic": ns_diag,
        }

    tot_ns_verts = sum(o["orbit"] for o in ns_orbits)
    print(
        f"[({X},{Y},{A},{B})] NS complete in {ns_diag['elapsed_sec_int']}s: "
        f"{len(ns_orbits)} orbits, {tot_ns_verts:,} vertices",
        flush=True,
    )
    if ns_only:
        return {
            "scenario": [X, Y, A, B],
            "dimension_D": D,
            "n_vertices": N,
            "group_order": g_ord,
            "complete": False,
            "ns_complete": True,
            "ns_total_vertices": tot_ns_verts,
            "ns_orbits": ns_orbits,
            "diagnostic": ns_diag,
        }

    # 2. Seed positivity (bypassed at depth 0) + violating facets for all nonlocal NS orbits
    pos_c = tuple(int(x) for x in A_pos[0])
    pos_b = int(b_pos[0])
    pos_inc = (V @ A_pos[0] == pos_b).astype(np.int8)
    pos_key, pos_stab, pos_orb = eng.canon_facet(pos_inc, X, Y, A, B)

    known = {pos_key: (pos_c, pos_b, int(pos_inc.sum()), pos_stab, pos_orb, pos_inc)}
    expanded = {pos_key}
    queue = []

    def add(c, b, inc):
        key, stab, orb = eng.canon_facet(inc, X, Y, A, B)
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
        cert = None
        for c_ex, b_ex, _, _, _, inc_ex in known.values():
            lhs_ex = sum(c_ex[j] * pn[j] for j in range(D))
            if lhs_ex > b_ex * pd:
                cert = (c_ex, b_ex, inc_ex)
                break
        if cert is None:
            p = np.array(pn, dtype=np.float64) / float(pd)
            q = 0.998 * p + 0.002 * cent_f
            for attempt in range(50):
                scale = 0.0 if attempt == 0 else (1e-5 * (10.0 ** (attempt % 4)))
                obj = (q - cent_f) + (scale * rng.normal(size=D) if attempt > 0 else 0.0)
                res = linprog(-obj, A_ub=U, b_ub=b_ub, bounds=bounds, method="highs-ds")
                if res.success and (-res.fun) > 1.00001:
                    cand = certify_facet_from_approx(V, res.x, cent_num, cent_den)
                    if cand is not None:
                        c_cand, b_cand, inc_cand = cand
                        lhs = sum(c_cand[j] * pn[j] for j in range(D))
                        if lhs > b_cand * pd:
                            cert = cand
                            break
        assert cert is not None, f"Failed to certify violating facet for NS orbit denom={pd}"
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

    print(
        f"[({X},{Y},{A},{B})] Seeded {len(known)} classes from {len(ns_witnesses)} nonlocal NS orbits",
        flush=True,
    )

    proof_info = {}
    aborted_reason = None
    while queue:
        if deadline is not None and time.time() > deadline:
            aborted_reason = f"time_limit_exceeded ({time.time() - t0:.1f}s)"
            break
        if max_classes is not None and len(known) > max_classes:
            aborted_reason = f"max_classes_exceeded ({len(known)} > {max_classes})"
            break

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

        did_direct = False
        tried_direct = False
        if nsat <= direct_threshold or stab < 8:
            tried_direct = True
            t_lim = 15.0 if stab >= 8 else 120.0
            if deadline is not None:
                t_lim = min(t_lim, max(1.0, deadline - time.time()))
            cap = 180000 if stab >= 8 else 350000
            st, rcs, rbs, _, peak = eng.dd_facets_of_points(V_sub, max_rays=cap, time_limit=t_lim)
            if st == 0:
                did_direct = True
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

        if not did_direct:
            A_pos_F, b_pos_F = substitute_hyperplane_exact(A_pos, b_pos, c, b, j_drop)
            H_glob_v, H_glob_pos = eng.build_stabilizer(inc, X, Y, A, B, stab)
            H_f_v = restrict_inv_perms_u16(H_glob_v, sat_idx)
            try:
                ridge_orbits, stats = expand_face_ns_bypass(
                    eng,
                    V_sub,
                    A_pos_F,
                    b_pos_F,
                    H_f_v,
                    H_glob_pos,
                    depth=1,
                    direct_dd_time=6.0,
                    direct_dd_max_rays=120000,
                    deadline=deadline,
                    skip_initial_dd=tried_direct,
                )
            except (TimeoutError, RuntimeError) as exc:
                aborted_reason = str(exc)
                break
            adj_set = set()
            for r_c_sub, r_b, _, _ in ridge_orbits:
                nc, nb, ninc_l = exact_rotate_from_ridge_ineq(V_list, c, b, inc.tolist(), r_c_sub, r_b, j_drop)
                _, nkey = add(nc, nb, np.array(ninc_l, dtype=np.int8))
                adj_set.add(nkey)
            stats["n_adj_classes"] = int(len(adj_set))
            proof_info[key] = stats

        print(
            f"  [({X},{Y},{A},{B}) OK #{len(proof_info):3d}] |V|={nsat:3d}, |G_f|={stab:7d}, orb={orb:10,d}, "
            f"method={proof_info[key]['method']}, classes={len(known)}, q={len(queue)}, t={time.time()-t0:.1f}s",
            flush=True,
        )

    if aborted_reason is not None:
        total_facets_so_far = sum(v[4] for v in known.values())
        print(
            f"[({X},{Y},{A},{B})] STOPPED ({aborted_reason}): "
            f"expanded={len(proof_info)}, discovered_classes={len(known)}, facets_so_far={total_facets_so_far:,}",
            flush=True,
        )
        return {
            "scenario": [X, Y, A, B],
            "dimension_D": D,
            "n_vertices": N,
            "group_order": g_ord,
            "complete": False,
            "ns_total_vertices": tot_ns_verts,
            "ns_orbits_count": len(ns_orbits),
            "classes_discovered": len(known),
            "classes_expanded": len(proof_info),
            "queue_remaining": len(queue),
            "facets_discovered": total_facets_so_far,
            "aborted_reason": aborted_reason,
            "wall_sec_int": int(round(time.time() - t0)),
        }

    # Exact verification & OQP #26.B quantum-violation certification of every discovered class
    rows = sorted(known.items(), key=lambda kv: (-kv[1][2], -kv[1][3], kv[0]))
    total_facets = sum(v[4] for v in known.values())
    classes_out = []
    n_violated = 0
    n_unviolated = 0
    for idx, (k, (c, b, nsat, stab, orb, inc)) in enumerate(rows, 1):
        f_chk = verify_facet_exact(V_list, c, b)
        assert f_chk["is_facet"] and f_chk["n_sat"] == nsat and f_chk["affine_rank"] == D - 1
        sig = effective_outcome_signature(X, Y, A, B, inc.tolist())
        fam = classify_family_name(X, Y, A, B, sig)
        q_cert = None
        if k != pos_key and not skip_quantum:
            q_cert = find_exact_quantum_violation_general(X, Y, A, B, c, b, seed=1000 + idx)
            if q_cert is not None and q_cert["violated"]:
                n_violated += 1
            else:
                n_unviolated += 1
                print(
                    f"  [WARNING] Class {idx} ({fam}, |V|={nsat}, max_coef={max(max(abs(x) for x in c), abs(b))}) "
                    f"NOT yet violated!",
                    flush=True,
                )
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
                "quantum_violation": q_cert,
            }
        )

    elapsed_int = int(round(time.time() - t0))
    print(
        f"*** COMPLETE ({X},{Y},{A},{B}) in {time.time()-t0:.2f}s: "
        f"{len(classes_out)} classes, {total_facets:,} facets, "
        f"OQP26B violated={n_violated}/{len(classes_out)-1} (unviolated={n_unviolated}) ***",
        flush=True,
    )
    return {
        "scenario": [X, Y, A, B],
        "dimension_D": D,
        "n_vertices": N,
        "group_order": g_ord,
        "complete": True,
        "n_classes": len(classes_out),
        "total_facets": total_facets,
        "ns_total_vertices": tot_ns_verts,
        "ns_orbits": ns_orbits,
        "ns_violation_witnesses": ns_witnesses,
        "oqp26b_all_violated": (not skip_quantum and n_unviolated == 0),
        "wall_sec_int": elapsed_int,
        "classes": classes_out,
    }


SCENARIO_MAP = {
    "2222": (2, 2, 2, 2, "baseline_2222.json"),
    "2332": (2, 3, 3, 2, "baseline_2332.json"),
    "3332": (3, 3, 3, 2, "baseline_3332.json"),
    "2333": (2, 3, 3, 3, "baseline_2333.json"),
    "2342": (2, 3, 4, 2, "complete_2342.json"),
    "2442": (2, 4, 4, 2, "complete_2442.json"),
    "4332": (4, 3, 3, 2, "complete_4332.json"),
    "3342": (3, 3, 4, 2, "complete_3342.json"),
}


def main():
    parser = argparse.ArgumentParser(description="Exact completeness prover for general (X,Y,A,B) Bell polytopes.")
    parser.add_argument(
        "--scenarios",
        default="2332,3332,2333",
        help="Comma-separated scenarios from {2222,2332,3332,2333,2342,2442,4332,3342}",
    )
    parser.add_argument("--time-limit", type=float, default=None, help="Optional per-scenario time limit in seconds")
    parser.add_argument("--max-classes", type=int, default=None, help="Optional max discovered classes cap")
    parser.add_argument("--ns-only", action="store_true", help="Only enumerate NS extreme vertices")
    parser.add_argument("--skip-quantum", action="store_true", help="Skip quantum violation search")
    parser.add_argument("--direct-threshold", type=int, default=100, help="Direct DD vertex threshold at depth 0")
    args = parser.parse_args()
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="oqp1_bell_p2_") as tmp:
        dd_lib, sym_lib = compile_c_libs(Path(tmp))
        eng = ExactEngineGeneral(dd_lib, sym_lib)
        for tok in args.scenarios.split(","):
            tok = tok.strip()
            if not tok:
                continue
            X, Y, A, B, fname = SCENARIO_MAP[tok]
            res = prove_scenario(
                eng,
                X,
                Y,
                A,
                B,
                direct_threshold=args.direct_threshold,
                time_limit=args.time_limit,
                max_classes=args.max_classes,
                ns_only=args.ns_only,
                skip_quantum=args.skip_quantum,
            )
            if res.get("complete"):
                out_path = DATA_DIR / fname
                out_path.write_text(json.dumps(res, indent=2) + "\n")
                print(f"Wrote {out_path}", flush=True)
            else:
                diag_path = DATA_DIR / f"diag_{tok}.json"
                diag_path.write_text(json.dumps(res, indent=2) + "\n")
                print(f"Wrote diagnostic {diag_path}", flush=True)


if __name__ == "__main__":
    main()
