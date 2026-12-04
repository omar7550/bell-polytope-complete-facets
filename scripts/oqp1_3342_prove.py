"""Exact completeness prover for Bell polytopes with a Balinski stop rule and a face-level cone fallback.

This script extends the recursive no-signalling-bypass adjacency decomposition of
`scripts/oqp1_bell_phase2_prove.py` (which it imports unchanged) by exact engine upgrades.  The
two planned ones:

(a) Balinski stop rule.  The ridge graph of a d-dimensional polytope is d-connected
    (Balinski's theorem applied to the polar polytope).  During an adjacency decomposition
    modulo a group H, call an orbit *treated* once every ridge of its representative has been
    enumerated and every neighbour registered.  If at least one orbit is treated and the
    untreated orbits contain at most d - 1 facets IN TOTAL, the list of known orbits is complete.
    The test compares exact integers only: orbit sizes |H| / |Stab_H(f)| and the dimension d,
    which is certified by an exact rank computation.  The rule is NOT sound when applied to each
    untreated orbit separately (several small orbits can separate the graph together), so the
    sum over all untreated orbits is used.

(b) Cone fallback for face tangent cones.  At a vertex w of the outer polytope NS_F of a face F,
    the edges of NS_F at w are the extreme rays of the tangent cone {d : a_k . d >= 0}, where the
    a_k are the active positivity normals.  When the double description of that cone does not
    finish, the rays are enumerated modulo the stabiliser H_w through polarity: the direction
    d0 from w to the barycentre of the vertices of F is H_w-invariant and satisfies
    a_k . d0 > 0 for every active row, so the points u_k = (L / (a_k . d0)) a_k (L the least
    common multiple of the a_k . d0) lie on one hyperplane, and the facets of conv{u_k}
    correspond to the extreme rays of the tangent cone.  These facets are enumerated by the
    adjacency decomposition with the stop rule (a).

Three more were added during the work on (3,3,4,2); each is described where it is implemented:

(c) the outer vertices of a facet of a face are obtained by slicing the outer polytope of the
    face (`--slice`), which needs no tangent cone at a deterministic vertex;
(d) complete facet lists of sub-faces that occur again inside one class are reused;
(e) the facets of a face that lies in a facet of the polytope with a complete ridge list are
    read off that list as the inclusion-maximal intersections (`--containers`).

Floating-point numbers are used only to propose candidates (linear-programming seeds and a
pre-filter); every candidate is rebuilt and checked with exact integer arithmetic before it is
used, and no floating-point number is written to a certificate.
"""
from __future__ import annotations

import argparse
import hashlib
import heapq
import importlib.util
import json
import math
import os
import tempfile
import time
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from qc_lab.bell_polytope_general import (
    build_positivity_ineqs,
    build_scenario,
    effective_outcome_signature,
    exact_rank_q,
    exact_rotate_from_ridge_ineq,
    group_order,
    verify_facet_exact,
    verify_ns_vertex_exact,
)

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
DATA_DIR = ROOT / "data" / "oqp1_3342"


def _load_phase2():
    spec = importlib.util.spec_from_file_location(
        "oqp1_bell_phase2_prove", SCRIPTS / "oqp1_bell_phase2_prove.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


p2 = _load_phase2()

ExactEngineGeneral = p2.ExactEngineGeneral
SANITIZE_FLAGS = ("-fsanitize=undefined", "-fno-sanitize-recover=all", "-g")


def inc_to_z(inc, n_words: int) -> np.ndarray:
    """Incidence vector as 64-bit words (bit i of the set in bit i & 63 of word i >> 6)."""
    bits = np.zeros(n_words * 64, dtype=np.uint8)
    arr = np.asarray(inc)
    bits[: arr.shape[0]] = arr != 0
    return np.packbits(bits, bitorder="little").view("<u8").astype(np.uint64)


def compile_c_libs(build_dir: Path, sanitize: bool | None = None):
    """Compile and load the two C kernels of the earlier prover (unchanged sources).

    With `sanitize` (or the environment variable OQP1_3342_SANITIZE=1) both libraries are built
    with the undefined-behaviour sanitizer and abort on the first finding.
    """
    if sanitize is None:
        sanitize = os.environ.get("OQP1_3342_SANITIZE", "") == "1"
    if not sanitize:
        return p2.compile_c_libs(build_dir)
    real_subprocess = p2.subprocess

    class _WithFlags:
        @staticmethod
        def run(cmd, *args, **kwargs):
            cmd = list(cmd)
            return real_subprocess.run([cmd[0], *SANITIZE_FLAGS, *cmd[1:]], *args, **kwargs)

    p2.subprocess = _WithFlags
    try:
        libs = p2.compile_c_libs(build_dir)
    finally:
        p2.subprocess = real_subprocess
    print("[build] sanitizer build of both C kernels loaded", flush=True)
    return libs

certify_facet_from_approx = p2.certify_facet_from_approx
restrict_inv_perms_u16 = p2.restrict_inv_perms_u16
substitute_hyperplane_exact = p2.substitute_hyperplane_exact
classify_family_name = p2.classify_family_name
find_exact_quantum_violation_general = p2.find_exact_quantum_violation_general
_exact_pos_zero_matrix = p2._exact_pos_zero_matrix
_exact_barycentric_inv = p2._exact_barycentric_inv
_arr_max_abs_i64 = p2._arr_max_abs_i64
_uniform_scaled_cg = p2._uniform_scaled_cg

RANK_PRIME = 2147483647  # 2^31 - 1, so that products of two residues fit in a signed 64-bit integer
FLAG_SEARCH_LIMIT = 256  # flags examined when a container of a face is looked for
SECTION_INT_LIMIT = 1 << 60

ENGINE_STATS: Counter = Counter()
# Direct double description of ridges: optional patience, forced bypass depth (tests), and a size
# above which no direct attempt is made at recursion depth >= 2.
DD_POLICY: dict = {
    "sub_time": None,
    "sub_cap": None,
    "force_bypass_depth": 0,
    "sub_skip_vertices": None,
    "d2_time": None,
    "d2_skip_vertices": None,
}
PROGRESS_STACK: list = []  # one record per face currently being expanded by the bypass
TRACE_DEPTH = 1  # bypass progress lines are printed for faces up to this recursion depth


def progress_snapshot() -> list:
    """Integer-only copy of the bypass recursion stack (used in diagnostics of stopped runs)."""
    now = time.time()
    out = []
    for rec in PROGRESS_STACK:
        item = {k: int(v) if isinstance(v, (int, np.integer)) else v for k, v in rec.items() if k != "started"}
        item["elapsed_sec_int"] = int(round(now - rec["started"]))
        out.append(item)
    return out


# ---------------------------------------------------------------------------------------------
# Exact helpers
# ---------------------------------------------------------------------------------------------


def rank_mod_p(rows, p: int = RANK_PRIME) -> int:
    """Rank of an integer matrix over GF(p).

    A minor that is non-zero modulo p is non-zero over Z, hence rank over Q >= rank over GF(p).
    In particular a result equal to the number of columns proves full column rank over Q.
    """
    arr = np.asarray(rows)
    if arr.size == 0:
        return 0
    if arr.dtype == object:
        mat = np.array([[int(x) % p for x in row] for row in arr], dtype=np.int64)
    else:
        mat = np.ascontiguousarray(np.mod(arr.astype(np.int64, copy=False), p), dtype=np.int64)
    m, n = mat.shape
    rank = 0
    for col in range(n):
        if rank == m:
            break
        nz = np.flatnonzero(mat[rank:, col])
        if nz.size == 0:
            continue
        piv = rank + int(nz[0])
        if piv != rank:
            mat[[rank, piv]] = mat[[piv, rank]]
        inv = pow(int(mat[rank, col]), p - 2, p)
        mat[rank] = (mat[rank] * inv) % p
        below = rank + 1 + np.flatnonzero(mat[rank + 1 :, col])
        if below.size:
            fac = mat[below, col][:, None]
            mat[below] = (mat[below] - fac * mat[rank][None, :]) % p
        rank += 1
    return rank


def valid_positivity_facets(eng, V_face: np.ndarray, A_pos_face: np.ndarray, b_pos_face: np.ndarray, H_v: np.ndarray):
    """Orbits of the facets of conv(V_face) cut out by positivity rows (exact rank test).

    Same result as the routine of the earlier prover; the rank is first bounded from below
    modulo a prime, and the rational rank is computed only when that bound is not conclusive.
    """
    m_f, dim_f = V_face.shape
    n_words = max(1, (m_f + 63) >> 6)
    orbits = {}
    checked_keys: set = set()
    for i in range(len(A_pos_face)):
        row = A_pos_face[i]
        rhs = int(b_pos_face[i])
        if not any(int(x) != 0 for x in row):
            continue
        vals = p2._exact_matvec_int(V_face, row)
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
        if rank_mod_p(diffs) != dim_f - 1 and exact_rank_q(diffs.tolist()) != dim_f - 1:
            continue
        orbits[rk] = (tuple(int(x) for x in row), rhs, inc, rs)
    return list(orbits.values())


def certify_full_dimension(V_pts: np.ndarray) -> None:
    """Exact proof that conv(V_pts) has dimension equal to the number of coordinates."""
    m_f, dim_f = V_pts.shape
    assert m_f >= dim_f + 1, f"Too few points for a {dim_f}-dimensional polytope: {m_f}"
    if V_pts.dtype == object or _arr_max_abs_i64(V_pts) >= (1 << 61):
        diffs = [[int(V_pts[i, j]) - int(V_pts[0, j]) for j in range(dim_f)] for i in range(1, m_f)]
        diffs_arr = np.array(diffs, dtype=object)
    else:
        diffs_arr = V_pts[1:] - V_pts[0]
    if rank_mod_p(diffs_arr) == dim_f:
        return
    diffs_py = [[int(x) for x in row] for row in diffs_arr]
    assert exact_rank_q(diffs_py) == dim_f, f"Point set is not {dim_f}-dimensional"


_I31 = 1 << 31
_I62 = 1 << 62


def _max_fraction_exact(t: np.ndarray, s: np.ndarray) -> tuple[int, int]:
    """Exact maximum of t[i] / s[i] (all s[i] > 0, |t[i]|, |s[i]| < 2^31) by integer cross-multiplication."""
    bi = 0
    while True:
        tb, sb = t[bi], s[bi]
        greater = np.flatnonzero(t * sb > tb * s)
        if greater.size == 0:
            return int(tb), int(sb)
        bi = int(greater[greater.size // 2])


def rotate_ridge_exact(
    V_arr: np.ndarray,
    V_list: list,
    c: tuple[int, ...],
    b: int,
    inc_f: np.ndarray,
    r_c_sub,
    r_b: int,
    j_drop: int,
) -> tuple[tuple[int, ...], int, np.ndarray]:
    """Exact ridge rotation f' = primitive(r + alpha* f); 64-bit vectorised when every product is safe.

    Same result as qc_lab.bell_polytope_general.exact_rotate_from_ridge_ineq, which is used
    whenever a bound check fails.
    """
    N, D = V_arr.shape
    if V_arr.dtype == np.int64:
        r_full = [0] * D
        ptr = 0
        for col in range(D):
            if col != j_drop:
                r_full[col] = int(r_c_sub[ptr])
                ptr += 1
        max_v = _arr_max_abs_i64(V_arr)
        max_r = max(max(abs(x) for x in r_full), abs(int(r_b)))
        max_c = max(max(abs(int(x)) for x in c), abs(int(b)))
        if (D * max_v + 1) * max(max_r, max_c) < _I31:
            out = np.flatnonzero(inc_f == 0)
            if out.size == 0:
                raise ValueError("No vertices outside facet")
            V_out = V_arr[out]
            tv = V_out @ np.array(r_full, dtype=np.int64) - np.int64(int(r_b))
            sv = np.int64(int(b)) - V_out @ np.array([int(x) for x in c], dtype=np.int64)
            if int(sv.min()) <= 0:
                raise ValueError("Non-saturating vertex does not have strict slack in facet")
            t_best, s_best = _max_fraction_exact(tv, sv)
            alpha = Fraction(t_best, s_best)
            num, den = alpha.numerator, alpha.denominator
            nc = [r_full[j] * den + num * int(c[j]) for j in range(D)]
            nb = int(r_b) * den + num * int(b)
            g = abs(nb)
            for x in nc:
                g = math.gcd(g, abs(x))
            nc_t = tuple(x // g for x in nc)
            nb //= g
            max_n = max(max(abs(x) for x in nc_t), abs(nb))
            if (D * max_v + 1) * max_n < _I62:
                vals = V_arr @ np.array(nc_t, dtype=np.int64)
                if int(vals.max()) > nb:
                    raise AssertionError("Rotated inequality invalid")
                return nc_t, nb, (vals == nb).astype(np.int8)
    nrc, nrb, ninc_l = exact_rotate_from_ridge_ineq(V_list, c, b, inc_f.tolist(), r_c_sub, r_b, j_drop)
    return nrc, nrb, np.array(ninc_l, dtype=np.int8)


def dd_facets_escalating(eng, V_pts: np.ndarray, max_rays: int, time_limit: float, first_cap: int = 4096):
    """Double description of conv(V_pts) with escalating ray caps (saves large allocations)."""
    cap = first_cap
    while cap < max_rays:
        t_a = time.time()
        res = eng.dd_facets_of_points(V_pts, max_rays=cap, time_limit=time_limit)
        if res[0] != -1:
            return res
        time_limit = max(0.05, time_limit - (time.time() - t_a))
        cap *= 16
    return eng.dd_facets_of_points(V_pts, max_rays=max_rays, time_limit=time_limit)


def tangent_rays_escalating(eng, gens: np.ndarray, max_rays: int, time_limit: float, first_cap: int = 4096):
    """Double description of the cone {r : gens r >= 0} with escalating ray caps."""
    cap = first_cap
    while cap < max_rays:
        t_a = time.time()
        res = eng.exact_tangent_rays_cone(gens, max_rays=cap, time_limit=time_limit)
        if res[0] != -1:
            return res
        time_limit = max(0.05, time_limit - (time.time() - t_a))
        cap *= 16
    return eng.exact_tangent_rays_cone(gens, max_rays=max_rays, time_limit=time_limit)


# ---------------------------------------------------------------------------------------------
# (a) Adjacency decomposition modulo H with the Balinski stop rule
# ---------------------------------------------------------------------------------------------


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
    balinski: bool = True,
):
    """All H_v-orbits of facets of the full-dimensional polytope conv(V_pts).

    Returns (orbits, stats); each orbit is (c, b, incidence, stabiliser order) with
    c . v <= b valid and tight exactly on the incident points.
    """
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
        st, rcs, rbs, rzs, peak = dd_facets_escalating(eng, V_pts, cap, tlim)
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
            ENGINE_STATS["adm_direct_dd_calls"] += 1
            return list(orbits.values()), {
                "method": f"direct_dd_d{depth}",
                "max_depth": depth,
                "n_facets_raw": int(len(rcs)),
                "n_orbits": int(len(orbits)),
                "peak_rays": int(peak),
            }

    # The stop rule uses d = dim_f, so the dimension is certified exactly first.
    certify_full_dimension(V_pts)

    known = {}
    queue: list = []  # heap of (incidence count, insertion index, key): fewest incident points first
    untreated_facets = 0  # exact number of facets in the orbits still in the queue

    def reg(rc: tuple[int, ...], rb: int, inc_f: np.ndarray):
        nonlocal untreated_facets
        rk, rs = eng.canon_subgroup(inc_to_z(inc_f, n_words), H_v, m_f)
        if rk not in known:
            assert rs > 0 and n_sym % rs == 0
            known[rk] = (rc, rb, inc_f, rs)
            heapq.heappush(queue, (int(inc_f.sum()), len(known), rk))
            untreated_facets += n_sym // rs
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
    n_treated = 0
    stop_untreated_orbits = 0
    stop_untreated_facets = 0
    stopped_by_balinski = False
    while queue:
        if deadline is not None and time.time() > deadline:
            raise TimeoutError("Deadline exceeded inside expand_polytope_adm_mod_H queue")
        if balinski and n_treated >= 1 and untreated_facets <= dim_f - 1:
            # Balinski stop: at least one orbit is treated and the untreated orbits contain
            # at most dim_f - 1 facets in total.
            assert untreated_facets == sum(n_sym // known[k][3] for _, _, k in queue)
            stopped_by_balinski = True
            stop_untreated_orbits = len(queue)
            stop_untreated_facets = untreated_facets
            break
        _, _, rk = heapq.heappop(queue)
        rc, rb, inc_f, rs = known[rk]
        untreated_facets -= n_sym // rs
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
            balinski=balinski,
        )
        sub_depth_used = max(sub_depth_used, int(sub_stats.get("max_depth", depth + 1)))
        for s_rc, s_rb, _, _ in sub_orbits:
            nrc, nrb, ninc = rotate_ridge_exact(V_pts, V_list, rc, rb, inc_f, s_rc, s_rb, j_drop)
            reg(nrc, nrb, ninc)
        n_treated += 1

    tot_facets = sum(n_sym // v[3] for v in known.values())
    ENGINE_STATS["adm_recursive_calls"] += 1
    ENGINE_STATS["adm_orbits_treated"] += n_treated
    if stopped_by_balinski:
        ENGINE_STATS["balinski_stops"] += 1
        ENGINE_STATS["balinski_orbits_not_expanded"] += stop_untreated_orbits
    return list(known.values()), {
        "method": f"balinski_adm_d{depth}",
        "max_depth": int(sub_depth_used),
        "n_orbits": int(len(known)),
        "total_facets": int(tot_facets),
        "dimension": int(dim_f),
        "treated_orbits": int(n_treated),
        "balinski_stop": bool(stopped_by_balinski),
        "untreated_orbits": int(stop_untreated_orbits),
        "untreated_facets": int(stop_untreated_facets),
    }


# ---------------------------------------------------------------------------------------------
# (b) Extreme rays of a pointed cone modulo a group, through polarity
# ---------------------------------------------------------------------------------------------


def cone_extreme_rays_mod_H(
    eng: ExactEngineGeneral,
    gens: np.ndarray,
    d0: list[int],
    H_act: np.ndarray,
    deadline: float | None = None,
    direct_dd_time: float = 3.0,
    direct_dd_max_rays: int = 50000,
    balinski: bool = True,
    skip_initial_dd: bool = False,
):
    """All H_act-orbits of extreme rays of the pointed cone {r : gens[k] . r >= 0 for all k}.

    d0 must be an integer vector with gens[k] . d0 > 0 for every k (an interior ray).
    Returns (reps, stats) with reps a list of (primitive ray, orbit size, incidence vector).
    """
    m, D = gens.shape
    gens_py = [[int(x) for x in row] for row in gens]
    s = [sum(g[j] * d0[j] for j in range(D)) for g in gens_py]
    assert all(v > 0 for v in s), "d0 is not an interior ray of the cone"
    lcm_s = 1
    for v in s:
        lcm_s = math.lcm(lcm_s, v)
    U_py = [[(lcm_s // s[k]) * g[j] for j in range(D)] for k, g in enumerate(gens_py)]
    max_abs = max(abs(x) for row in U_py for x in row)
    if max_abs >= SECTION_INT_LIMIT:
        raise OverflowError(f"Scaled cone section exceeds the 64-bit engine range: max_abs={max_abs}")
    j_drop = next(j for j in range(D) if d0[j] != 0)
    cols = [col for col in range(D) if col != j_drop]
    U = np.ascontiguousarray(np.array(U_py, dtype=np.int64)[:, cols])

    orbits, stats = expand_polytope_adm_mod_H(
        eng,
        U,
        H_act,
        seed_facets=None,
        depth=1,
        direct_dd_time=direct_dd_time,
        direct_dd_max_rays=direct_dd_max_rays,
        deadline=deadline,
        skip_initial_dd=skip_initial_dd,
        balinski=balinski,
    )
    n_sym = H_act.shape[0]
    reps: list[tuple[tuple[int, ...], int, np.ndarray]] = []
    for c_sub, b_sub, inc_f, stab_r in orbits:
        assert n_sym % stab_r == 0
        c_pad = [0] * D
        ptr = 0
        for j in range(D):
            if j != j_drop:
                c_pad[j] = int(c_sub[ptr])
                ptr += 1
        r_raw = [int(b_sub) * d0[j] - lcm_s * c_pad[j] for j in range(D)]
        g = 0
        for x in r_raw:
            g = math.gcd(g, abs(x))
        assert g > 0
        r_prim = tuple(x // g for x in r_raw)
        # Exact check: r_prim lies in the cone and is tight exactly on the incident generators,
        # which span a hyperplane (so r_prim spans an extreme ray).
        tight_rows = []
        for k in range(m):
            dot = sum(gens_py[k][j] * r_prim[j] for j in range(D))
            assert dot >= 0, "Lifted ray leaves the cone"
            assert (dot == 0) == bool(inc_f[k]), "Lifted ray incidence mismatch"
            if dot == 0:
                tight_rows.append(gens_py[k])
        if rank_mod_p(np.array(tight_rows, dtype=object)) != D - 1:
            assert exact_rank_q(tight_rows) == D - 1, "Lifted ray is not extreme"
        reps.append((r_prim, n_sym // stab_r, np.asarray(inc_f, dtype=np.int8)))
    return reps, stats


def _split_rays(reps: list, D: int):
    """Split (ray, multiplicity, ...) records into a 64-bit batch and an arbitrary-precision remainder."""
    small = [(rec[0], rec[1]) for rec in reps if max(abs(x) for x in rec[0]) < (1 << 50)]
    big = [(rec[0], rec[1]) for rec in reps if max(abs(x) for x in rec[0]) >= (1 << 50)]
    rays_i64 = (
        np.ascontiguousarray(np.array([r for r, _ in small], dtype=np.int64))
        if small
        else np.empty((0, D), dtype=np.int64)
    )
    return rays_i64, [mu for _, mu in small], big


def cross_check_cone_against_dd(
    eng: ExactEngineGeneral,
    gens: np.ndarray,
    d0: list[int],
    H_act: np.ndarray,
    dd_rays_i64: np.ndarray,
    dd_big_rays: list,
    deadline: float | None = None,
    balinski: bool = True,
) -> dict:
    """Compare the polarity enumeration modulo H_act with a finished double description.

    The orbit keys of the tight sets must coincide and the orbit sizes must add up to the number
    of rays found by the double description.
    """
    m, D = gens.shape
    n_words = max(1, (m + 63) >> 6)
    gens_py = [[int(x) for x in row] for row in gens]
    dd_keys: Counter = Counter()
    n_dd = len(dd_rays_i64) + len(dd_big_rays)
    incs: list[np.ndarray] = []
    gens_i64_ok = gens.dtype == np.int64 and len(dd_rays_i64) > 0
    if gens_i64_ok and D * _arr_max_abs_i64(gens) * _arr_max_abs_i64(dd_rays_i64) < _I62:
        zero = (dd_rays_i64 @ gens.T) == 0
        incs.extend(zero[i].astype(np.int8) for i in range(len(dd_rays_i64)))
        slow_rays = [tuple(int(x) for x in r) for r in dd_big_rays]
    else:
        slow_rays = [tuple(int(x) for x in row) for row in dd_rays_i64] + [
            tuple(int(x) for x in r) for r in dd_big_rays
        ]
    for r in slow_rays:
        incs.append(
            np.array([1 if sum(gens_py[k][j] * r[j] for j in range(D)) == 0 else 0 for k in range(m)], dtype=np.int8)
        )
    for inc in incs:
        rk, _ = eng.canon_subgroup(inc_to_z(inc, n_words), H_act, m)
        dd_keys[rk] += 1
    reps, stats = cone_extreme_rays_mod_H(
        eng, gens, d0, H_act, deadline=deadline, balinski=balinski, skip_initial_dd=True
    )
    adm_keys: dict = {}
    for _, mu, inc in reps:
        rk, _ = eng.canon_subgroup(inc_to_z(inc, n_words), H_act, m)
        assert rk not in adm_keys, "Polarity enumeration returned two representatives of one orbit"
        adm_keys[rk] = mu
    assert set(adm_keys) == set(dd_keys), (
        f"Cone cross-check failed: {len(adm_keys)} orbits by polarity vs {len(dd_keys)} by double description"
    )
    for rk, mu in adm_keys.items():
        assert dd_keys[rk] == mu, "Cone cross-check failed: orbit size mismatch"
    assert sum(adm_keys.values()) == n_dd
    ENGINE_STATS["cone_cross_checks"] += 1
    ENGINE_STATS["cone_cross_check_rays"] += n_dd
    if stats.get("balinski_stop"):
        ENGINE_STATS["cone_cross_checks_with_balinski_stop"] += 1
    return stats


# ---------------------------------------------------------------------------------------------
# No-signalling vertices: complete orbit list with exact edge counts
# ---------------------------------------------------------------------------------------------


def prove_ns_vertices_complete(
    eng: ExactEngineGeneral,
    X: int,
    Y: int,
    A: int,
    B: int,
    tangent_max_rays: int = 400000,
    tangent_time_limit: float = 120.0,
    deadline: float | None = None,
    balinski: bool = True,
    cross_check: bool = False,
):
    """Complete list of G-orbits of vertices of NS(X,Y,A,B) by traversal of its edge graph.

    For every orbit representative all edges are enumerated (double description of the tangent
    cone, or polarity modulo the stabiliser), and the number of edges into each orbit is recorded.
    """
    t0 = time.time()
    V_list, _, D = build_scenario(X, Y, A, B)
    V = np.array(V_list, dtype=np.int64)
    A_pos_l, b_pos_l, pos_coords = build_positivity_ineqs(X, Y, A, B)
    A_pos = np.array(A_pos_l, dtype=np.int64)
    b_pos = np.array(b_pos_l, dtype=np.int64)
    M = len(A_pos)
    g_ord = group_order(X, Y, A, B)
    pos_to_flat = np.array([(x * A + a) * (Y * B) + (y * B + b) for (x, y, a, b) in pos_coords], dtype=np.int32)
    p_unif_ab = _uniform_scaled_cg(X, Y, A, B)
    AB = A * B

    def mask_to_key(zm: np.ndarray):
        T = np.zeros(X * A * Y * B, dtype=np.uint8)
        T[pos_to_flat[zm.astype(bool)]] = 1
        return eng.canon_ns(T, X, Y, A, B)

    p0_num = tuple(int(x) for x in V[0])
    z0 = (b_pos - A_pos @ V[0] == 0).astype(np.int8)
    k0, s0, o0 = mask_to_key(z0)
    known_ns = {k0: (p0_num, 1, z0, s0, o0)}
    queue = [k0]
    edge_counts: dict = {}
    edge_targets: dict = {}
    tangent_info: dict = {}

    def diag(status: str, **extra):
        out = {
            "status": status,
            "orbits_discovered": len(known_ns),
            "orbits_expanded": len(edge_counts),
            "elapsed_sec_int": int(round(time.time() - t0)),
        }
        out.update(extra)
        return out

    while queue:
        if deadline is not None and time.time() > deadline:
            return None, diag("timeout_ns")
        key = queue.pop(0)
        p_num, p_den, z_mask, stab, orb = known_ns[key]
        act_idx = np.flatnonzero(z_mask)
        gens = -A_pos[act_idx]
        t_lim_fast = 3.0 if stab >= 4 else tangent_time_limit
        cap_fast = 40000 if stab >= 4 else tangent_max_rays
        if deadline is not None:
            t_lim_fast = min(t_lim_fast, max(1.0, deadline - time.time()))
        st, rays_i64, big_rays, peak = tangent_rays_escalating(eng, gens, cap_fast, t_lim_fast)
        # Stabiliser-invariant interior ray: direction from w to the uniform distribution,
        # scaled so that every active normal has inner product p_den with it.
        d0 = [p_den * p_unif_ab[j] - AB * p_num[j] for j in range(D)]
        for k in range(len(act_idx)):
            assert sum(int(gens[k, j]) * d0[j] for j in range(D)) == p_den

        def stabiliser_on_active_rows():
            T_w = np.zeros(X * A * Y * B, dtype=np.uint8)
            T_w[pos_to_flat[z_mask.astype(bool)]] = 1
            H_pos_full = eng.build_ns_stabilizer(T_w, X, Y, A, B, stab)
            return restrict_inv_perms_u16(H_pos_full, act_idx)

        if st == 0:
            mult_i64 = [1] * len(rays_i64)
            big = [(r, 1) for r in big_rays]
            tangent_info[key] = {"method": "double_description", "ray_orbits": int(len(rays_i64) + len(big_rays))}
            if cross_check and len(act_idx) > D:
                cross_check_cone_against_dd(
                    eng, gens, d0, stabiliser_on_active_rows(), rays_i64, big_rays, deadline=deadline, balinski=balinski
                )
        elif stab >= 4:
            H_act = stabiliser_on_active_rows()
            try:
                reps, cstats = cone_extreme_rays_mod_H(eng, gens, d0, H_act, deadline=deadline, balinski=balinski)
            except TimeoutError:
                return None, diag(
                    "timeout_ns_cone_adm", denom=int(p_den), active_pos=int(len(act_idx)), dim_D=D, stab=int(stab)
                )
            rays_i64, mult_i64, big = _split_rays(reps, D)
            tangent_info[key] = {
                "method": "polarity_adm",
                "ray_orbits": int(len(reps)),
                "section_dimension": int(cstats.get("dimension", D - 1)),
                "treated_orbits": int(cstats.get("treated_orbits", 0)),
                "balinski_stop": bool(cstats.get("balinski_stop", False)),
                "untreated_orbits": int(cstats.get("untreated_orbits", 0)),
                "untreated_rays": int(cstats.get("untreated_facets", 0)),
                "adm_method": str(cstats["method"]),
            }
            print(
                f"    [NS cone] denom={p_den}, act={len(act_idx)}, |H_w|={stab:,} -> {len(reps)} ray orbits, "
                f"{sum(rec[1] for rec in reps):,} edges ({cstats['method']}, balinski_stop="
                f"{cstats.get('balinski_stop', False)}, untreated={cstats.get('untreated_facets', 0)})",
                flush=True,
            )
        else:
            return None, diag(
                f"tangent_dd_failed_st_{st}", denom=int(p_den), active_pos=int(len(act_idx)), dim_D=D, peak_rays=int(peak)
            )

        targets: Counter = Counter()
        slacks_py = [
            int(b_pos[j]) * p_den - sum(int(A_pos[j, col]) * p_num[col] for col in range(D)) for j in range(M)
        ]
        fallback_rays: list[tuple[tuple[int, ...], int]] = list(big)
        if len(rays_i64) > 0 and max(abs(x) for x in slacks_py) < (1 << 58):
            slacks_arr = np.array(slacks_py, dtype=np.int64)
            out_keys, out_stabs, out_bs, out_bu, out_fb = eng.batch_shoot_ns_global(
                rays_i64, A_pos, slacks_arr, z_mask, pos_to_flat, X, Y, A, B
            )
            for r_idx in range(len(rays_i64)):
                if out_fb[r_idx]:
                    fallback_rays.append((tuple(int(x) for x in rays_i64[r_idx]), mult_i64[r_idx]))
                    continue
                nk = tuple(int(x) for x in out_keys[r_idx])
                targets[nk] += mult_i64[r_idx]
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
                    int(b_pos[j]) * nden - sum(int(A_pos[j, col]) * nnum[col] for col in range(D)) for j in range(M)
                ]
                assert min(nslacks) == 0
                nz = np.array([1 if v == 0 else 0 for v in nslacks], dtype=np.int8)
                ns = int(out_stabs[r_idx])
                assert ns > 0 and g_ord % ns == 0
                known_ns[nk] = (nnum, nden, nz, ns, g_ord // ns)
                queue.append(nk)
        else:
            fallback_rays.extend(
                (tuple(int(x) for x in rays_i64[i]), mult_i64[i]) for i in range(len(rays_i64))
            )

        for d_vec, mu in fallback_rays:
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
                int(b_pos[j]) * nden - sum(int(A_pos[j, col]) * nnum[col] for col in range(D)) for j in range(M)
            ]
            assert min(nslacks) == 0
            nz = np.array([1 if v == 0 else 0 for v in nslacks], dtype=np.int8)
            nk, ns, no = mask_to_key(nz)
            targets[nk] += mu
            if nk not in known_ns:
                known_ns[nk] = (nnum, nden, nz, ns, no)
                queue.append(nk)

        edge_targets[key] = targets
        edge_counts[key] = int(sum(targets.values()))
        assert edge_counts[key] >= D, "A vertex of a D-dimensional polytope has at least D edges"

    ordered = sorted(known_ns.items(), key=lambda kv: (kv[1][1], -kv[1][3], kv[0]))
    index_of = {k: i for i, (k, _) in enumerate(ordered)}
    n_orb = len(ordered)
    edge_matrix = [[0] * n_orb for _ in range(n_orb)]
    for k, targets in edge_targets.items():
        for nk, cnt in targets.items():
            edge_matrix[index_of[k]][index_of[nk]] += int(cnt)
    # Double counting of the edges between two orbits: |O_i| * n_ij == |O_j| * n_ji.
    for i in range(n_orb):
        for j in range(n_orb):
            assert ordered[i][1][4] * edge_matrix[i][j] == ordered[j][1][4] * edge_matrix[j][i], (
                f"Edge double-counting identity fails for NS orbits {i + 1}, {j + 1}"
            )
    out = []
    for i, (k, (pn, pd, zm, st, ob)) in enumerate(ordered):
        chk = verify_ns_vertex_exact(A_pos_l, b_pos_l, pn, pd)
        assert chk["is_extreme_vertex"]
        rec = {
            "denom": int(pd),
            "active_pos": int(zm.sum()),
            "stab": int(st),
            "orbit": int(ob),
            "edges_certified": int(edge_counts[k]),
            "edges_to_orbit": [int(x) for x in edge_matrix[i]],
            "tangent_cone": tangent_info[k],
            "p_num": list(pn),
        }
        out.append(rec)
    return out, {"status": "complete", "elapsed_sec_int": int(round(time.time() - t0))}


# ---------------------------------------------------------------------------------------------
# Outer vertices of a facet by slicing the outer polytope of its parent face
# ---------------------------------------------------------------------------------------------
#
# Let Phi be a face with outer polytope NS_Phi and let Psi be a facet of Phi with valid
# inequality r <= 0.  NS_Psi is the slice of NS_Phi by the hyperplane r = 0, so its vertices are
#   (1) the vertices of NS_Phi with r = 0, and
#   (2) the points where r = 0 on an edge of NS_Phi whose endpoints have r > 0 and r < 0.
# An endpoint with r > 0 violates an inequality that is valid on Phi, so it is not a vertex of
# Phi.  Hence all vertices of NS_Psi follow from the vertices of NS_Phi and the edges at those
# vertices of NS_Phi that are not vertices of Phi; the highly degenerate tangent cones at the
# vertices of Phi are never needed.  Everything is done modulo the group of Phi: its elements
# run over the orbit of Psi, and each slice is carried back to Psi.
#
# Points are handled as integer probability tables t(a,b|x,y) (one entry per positivity row,
# sum over one pair of settings = denominator); the group permutes the table entries.


SLICING = {
    "enabled": False,
    "max_images": 100000,
    "cache": True,
    "cache_min_vertices": 100,
    "cache_dd_min_sec": 0.5,
    "full_stabilisers": True,
    "containers": False,
}
_TABLE_MAPS: dict = {}


class TableMaps:
    """Linear maps between Collins-Gisin coordinates and probability tables of a scenario."""

    def __init__(self, X: int, Y: int, A: int, B: int):
        self.scenario = (X, Y, A, B)
        A_pos_l, b_pos_l, coords = build_positivity_ineqs(X, Y, A, B)
        self.A_pos = np.array(A_pos_l, dtype=np.int64)
        self.b_pos = np.array(b_pos_l, dtype=np.int64)
        self.coords = coords
        self.M, self.D = self.A_pos.shape
        self.cell = {co: i for i, co in enumerate(coords)}
        S = np.zeros((self.D, self.M), dtype=np.int64)
        ptr = 0
        for x in range(X):
            for a in range(A - 1):
                for b in range(B):
                    S[ptr, self.cell[(x, 0, a, b)]] = 1
                ptr += 1
        for y in range(Y):
            for b in range(B - 1):
                for a in range(A):
                    S[ptr, self.cell[(0, y, a, b)]] = 1
                ptr += 1
        for x in range(X):
            for y in range(Y):
                for a in range(A - 1):
                    for b in range(B - 1):
                        S[ptr, self.cell[(x, y, a, b)]] = 1
                        ptr += 1
        assert ptr == self.D
        self.S = S
        nvec = np.zeros(self.M, dtype=np.int64)
        for a in range(A):
            for b in range(B):
                nvec[self.cell[(0, 0, a, b)]] = 1
        self.nvec = nvec

    def tables_of_cg(self, P_full: np.ndarray, dens: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Primitive integer tables of points given in full Collins-Gisin coordinates."""
        assert _arr_max_abs_i64(P_full) < (1 << 40) and _arr_max_abs_i64(dens) < (1 << 40)
        T = self.b_pos[None, :] * dens[:, None] - P_full @ self.A_pos.T
        assert int(T.min()) >= 0, "Point outside the no-signalling polytope"
        g = np.gcd(np.gcd.reduce(T, axis=1), dens)
        return T // g[:, None], dens // g

    def slack_weights(self, c_full, b: int) -> np.ndarray:
        """Table weights w with w . t = b * den - c . p for every point (inequality c . p <= b)."""
        return int(b) * self.nvec - np.array([int(x) for x in c_full], dtype=np.int64) @ self.S

    def generators(self) -> list[np.ndarray]:
        """Generators of the relabelling group as permutations of the table entries (new = old[g])."""
        X, Y, A, B = self.scenario
        gens = []

        def from_map(fn) -> np.ndarray:
            return np.array([self.cell[fn(*co)] for co in self.coords], dtype=np.int64)

        for x0 in range(X - 1):
            gens.append(from_map(lambda x, y, a, b, x0=x0: ((x0 + 1 if x == x0 else x0 if x == x0 + 1 else x), y, a, b)))
        for x0 in range(X):
            for a0 in range(A - 1):
                gens.append(
                    from_map(
                        lambda x, y, a, b, x0=x0, a0=a0: (
                            x, y, (a0 + 1 if a == a0 else a0 if a == a0 + 1 else a) if x == x0 else a, b
                        )
                    )
                )
        for y0 in range(Y - 1):
            gens.append(from_map(lambda x, y, a, b, y0=y0: (x, (y0 + 1 if y == y0 else y0 if y == y0 + 1 else y), a, b)))
        for y0 in range(Y):
            for b0 in range(B - 1):
                gens.append(
                    from_map(
                        lambda x, y, a, b, y0=y0, b0=b0: (
                            x, y, a, (b0 + 1 if b == b0 else b0 if b == b0 + 1 else b) if y == y0 else b
                        )
                    )
                )
        if X == Y and A == B:
            gens.append(from_map(lambda x, y, a, b: (y, x, b, a)))
        return gens


def get_table_maps(X: int, Y: int, A: int, B: int) -> TableMaps:
    key = (X, Y, A, B)
    if key not in _TABLE_MAPS:
        _TABLE_MAPS[key] = TableMaps(X, Y, A, B)
    return _TABLE_MAPS[key]


def lift_points(chain: list, P: np.ndarray, dens: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Full Collins-Gisin coordinates of points given in the reduced coordinates of a nested face.

    `chain` lists, from the facet of the polytope down to the face, the hyperplane (c, b, j_drop)
    of each face in the coordinates of its parent; coordinate j_drop is eliminated at that step.
    """
    P = np.ascontiguousarray(P, dtype=np.int64)
    dens = np.ascontiguousarray(dens, dtype=np.int64)
    for c, b, j in reversed(chain):
        n, dm1 = P.shape
        d = dm1 + 1
        cols = [k for k in range(d) if k != j]
        cj = int(c[j])
        acj = abs(cj)
        c_cols = np.array([int(c[k]) for k in cols], dtype=np.int64)
        assert (dm1 * _arr_max_abs_i64(P) + _arr_max_abs_i64(dens) + 1) * max(_arr_max_abs_i64(c_cols), abs(int(b)), acj) < _I62
        new_p = np.empty((n, d), dtype=np.int64)
        new_p[:, cols] = P * acj
        new_p[:, j] = (1 if cj > 0 else -1) * (int(b) * dens - P @ c_cols)
        dens = dens * acj
        P = new_p
    return P, dens


def _min_fraction_exact(num: np.ndarray, den: np.ndarray) -> tuple[int, int]:
    """Exact minimum of num[i] / den[i] (den > 0, entries below 2^31) by integer cross-multiplication."""
    bi = 0
    while True:
        nb, db = num[bi], den[bi]
        less = np.flatnonzero(num * db < nb * den)
        if less.size == 0:
            return int(nb), int(db)
        bi = int(less[less.size // 2])


def _simplicial_cone_rays(gens: np.ndarray) -> np.ndarray | None:
    """Extreme rays of {r : gens r >= 0} for a square non-singular integer matrix gens.

    Ray k satisfies gens r_k = c e_k with c > 0.  The integer adjugate is proposed from a
    floating-point inverse and accepted only if gens @ rays^T == c * identity holds exactly.
    """
    dim = gens.shape[0]
    if gens.shape != (dim, dim) or gens.dtype != np.int64 or _arr_max_abs_i64(gens) >= (1 << 20):
        return None
    try:
        with np.errstate(all="ignore"):
            gf = gens.astype(np.float64)
            det = float(np.linalg.det(gf))
            if not math.isfinite(det) or abs(det) < 0.5 or abs(det) > float(1 << 40):
                return None
            d_int = int(round(det))
            adj = np.rint(np.linalg.inv(gf) * d_int)
            if not np.all(np.isfinite(adj)) or float(np.abs(adj).max()) >= float(1 << 31):
                return None
    except Exception:  # singular matrix or a numerical warning: use the exact double description
        return None
    rays = adj.astype(np.int64).T
    c = d_int
    if c < 0:
        rays = -rays
        c = -c
    if c == 0 or not np.array_equal(gens @ rays.T, c * np.eye(dim, dtype=np.int64)):
        return None
    g = np.gcd.reduce(rays, axis=1)
    return rays // g[:, None]


def edge_endpoints(
    eng: ExactEngineGeneral,
    A_rows: np.ndarray,
    b_rows: np.ndarray,
    nonzero: np.ndarray,
    p_num: tuple[int, ...],
    p_den: int,
    z_mask: np.ndarray,
    H_rows: np.ndarray | None,
    stab_w: int,
    deadline: float | None = None,
    center: tuple | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Endpoints (numerators, denominators) of the edges at a vertex of {A_rows p <= b_rows}.

    `center` = (numerators, denominator) of a point in the interior of the polytope (the
    barycentre of the face); it gives the interior ray of the polarity fallback.

    All edges are returned when the tangent cone is simplicial or its double description finishes;
    otherwise one edge per orbit of the stabiliser of the vertex (polarity), which is enough for
    slicing.  Every shortcut below is confirmed with exact integer arithmetic.
    """
    dim = A_rows.shape[1]
    M = len(A_rows)
    act_idx = np.flatnonzero(z_mask)
    gens = -A_rows[act_idx]
    R = _simplicial_cone_rays(gens) if len(act_idx) == dim else None
    if R is not None:
        ENGINE_STATS["slice_simplicial_cones"] += 1
        rays = None
    else:
        t_lim = 120.0 if deadline is None else min(120.0, max(1.0, deadline - time.time()))
        st, rays_i64, big_rays, _ = tangent_rays_escalating(eng, gens, 400000, t_lim, first_cap=256)
        if st == 0:
            rays = [tuple(int(x) for x in r) for r in big_rays]
            if not rays:
                R = np.ascontiguousarray(rays_i64, dtype=np.int64)
            else:
                rays = [tuple(int(x) for x in row) for row in rays_i64] + rays
        else:
            assert H_rows is not None, "Tangent cone of a nonlocal outer vertex did not finish"
            n_words = max(1, (M + 63) >> 6)
            keep_w = eng.filter_stabilizer(inc_to_z(z_mask, n_words), H_rows, M)
            assert len(keep_w) == stab_w
            H_act = restrict_inv_perms_u16(np.ascontiguousarray(H_rows[keep_w], dtype=np.uint16), act_idx)
            # Interior ray: the direction from the vertex to the given interior point (every active row has
            # a positive product with it, checked inside the polarity routine); without such a point one
            # is proposed by a linear program and accepted only after the same exact check.
            if center is not None:
                d0 = [p_den * int(center[0][j]) - int(center[1]) * p_num[j] for j in range(dim)]
            else:
                d0 = _interior_ray_of_cone(gens)
            reps, _ = cone_extreme_rays_mod_H(eng, gens, d0, H_act, deadline=deadline)
            rays = [r for r, _, _ in reps]
            ENGINE_STATS["slice_cone_fallbacks"] += 1

    free_mask = np.asarray(nonzero, dtype=bool) & (np.asarray(z_mask) == 0)
    if R is not None and A_rows.dtype == np.int64 and b_rows.dtype == np.int64:
        if len(R) == 0:
            return np.empty((0, dim), dtype=np.int64), np.empty(0, dtype=np.int64)
        p_arr = np.array(p_num, dtype=np.int64)
        A_free = A_rows[free_mask]
        max_a = _arr_max_abs_i64(A_rows)
        max_p = _arr_max_abs_i64(p_arr)
        max_r = _arr_max_abs_i64(R)
        max_b = _arr_max_abs_i64(b_rows)
        if (
            max_b * p_den + dim * max_a * max_p < _I31
            and dim * max_a * max_r < _I31
            and max(max_p, p_den, max_r) < _I31
        ):
            s_free = b_rows[free_mask] * np.int64(p_den) - A_free @ p_arr  # slacks, scaled by p_den, all > 0
            assert int(s_free.min()) > 0
            dots = R @ A_free.T
            pos = dots > 0
            assert bool(pos.any(axis=1).all()), "An edge of a bounded polytope must end"
            quot = np.full(dots.shape, np.inf)
            np.divide(s_free[None, :].astype(np.float64), dots, out=quot, where=pos)
            j_star = quot.argmin(axis=1)
            rows_i = np.arange(len(R))
            s_j = s_free[j_star]
            d_j = dots[rows_i, j_star]
            # Exact confirmation of the proposed minimum ratio: s_j / d_j <= s_k / d_k for all k with d_k > 0.
            exact_ok = ((s_j[:, None] * dots <= s_free[None, :] * d_j[:, None]) | ~pos).all(axis=1)
            for r_bad in np.flatnonzero(~exact_ok):
                idx = np.flatnonzero(pos[r_bad])
                bn, bd = _min_fraction_exact(s_free[idx], dots[r_bad, idx])
                s_j[r_bad], d_j[r_bad] = bn, bd
            # endpoint = p / p_den + (s_j / (p_den d_j)) * ray = (p d_j + s_j ray) / (p_den d_j)
            nums = p_arr[None, :] * d_j[:, None] + s_j[:, None] * R
            dens = np.int64(p_den) * d_j
            g = np.gcd(np.gcd.reduce(nums, axis=1), dens)
            return nums // g[:, None], dens // g
    if rays is None:
        rays = [tuple(int(x) for x in row) for row in R]
    slacks = [int(b_rows[j]) * p_den - sum(int(A_rows[j, col]) * p_num[col] for col in range(dim)) for j in range(M)]
    free = [j for j in range(M) if free_mask[j]]
    A_free_py = [[int(A_rows[j, col]) for col in range(dim)] for j in free]
    out_num = []
    out_den = []
    for d_vec in rays:
        best = None
        for row, j in zip(A_free_py, free):
            dj = sum(row[col] * d_vec[col] for col in range(dim))
            if dj > 0:
                lam = Fraction(slacks[j], p_den * dj)
                if best is None or lam < best:
                    best = lam
        assert best is not None and best > 0
        lnum, lden = best.numerator, best.denominator
        nden = p_den * lden
        nnum = [p_num[col] * lden + p_den * lnum * d_vec[col] for col in range(dim)]
        g = nden
        for x in nnum:
            g = math.gcd(g, abs(x))
        out_num.append([x // g for x in nnum])
        out_den.append(nden // g)
    return np.array(out_num, dtype=np.int64).reshape(len(rays), dim), np.array(out_den, dtype=np.int64)


class LazyEdges:
    """Edge endpoints (as tables) of the nonlocal outer vertices of a face, computed on first use."""

    MAX_ENTRIES = 150000  # bounds the memory of one face; entries are recomputed when needed again

    def __init__(self, compute):
        self._compute = compute
        self._cache: dict = {}

    def __getitem__(self, k: int):
        if k not in self._cache:
            if len(self._cache) >= self.MAX_ENTRIES:
                self._cache.clear()
            tabs, dens = self._compute(k)
            top = _arr_max_abs_i64(tabs)
            small = np.int8 if top < (1 << 7) else np.int16 if top < (1 << 15) else np.int32 if top < (1 << 31) else np.int64
            self._cache[k] = (tabs.astype(small), dens)  # stored compactly; tables hold small integers
            ENGINE_STATS["slice_edge_lists"] += 1
        tabs, dens = self._cache[k]
        return tabs.astype(np.int64), dens


def _interior_ray_of_cone(gens: np.ndarray) -> list[int]:
    """An integer vector with positive product with every generator of a pointed cone (exactly checked)."""
    m, dim = gens.shape
    res = linprog(
        np.zeros(dim), A_ub=-gens.astype(np.float64), b_ub=-np.ones(m), bounds=[(-1e6, 1e6)] * dim, method="highs-ds"
    )
    assert res.success, "No interior ray found for a tangent cone"
    for scale in (16, 256, 4096, 65536, 1 << 24):
        d0 = [int(round(float(v) * scale)) for v in res.x]
        if all(sum(int(gens[k, j]) * d0[j] for j in range(dim)) > 0 for k in range(m)):
            return d0
    raise AssertionError("Could not round an interior ray of a tangent cone")


def slice_events(
    rep_tables: np.ndarray,
    rep_dens: np.ndarray,
    nonlocal_idx: list[int],
    edge_tables: dict,
    perms: np.ndarray,
    omega: np.ndarray,
) -> dict:
    """Vertices of the slice, carried back by the group, as {zero pattern: (table, denominator)}.

    perms[t] is a table permutation g_t (new = old[g_t]); the images {p : g_t p in Psi} run over
    the orbit of Psi under the group of the parent.  omega are the table weights of the slack
    of Psi.  A vertex of the slice is determined by its zero pattern, which is used as the key.
    """
    n_t, M = perms.shape
    assert _arr_max_abs_i64(rep_tables) < (1 << 30) and _arr_max_abs_i64(omega) < (1 << 20)
    Om = np.empty((n_t, M), dtype=np.int64)
    for t in range(n_t):
        Om[t, perms[t]] = omega
    out: dict = {}

    def absorb(tables: np.ndarray, dens: np.ndarray) -> None:
        g = np.gcd(np.gcd.reduce(tables, axis=1), dens)
        tables = tables // g[:, None]
        dens = dens // g
        keys = np.packbits(tables == 0, axis=1)
        for i in range(len(tables)):
            kb = keys[i].tobytes()
            if kb not in out:
                out[kb] = (tables[i].copy(), int(dens[i]))

    S_rep = rep_tables @ Om.T
    ks, ts = np.nonzero(S_rep == 0)
    for lo in range(0, len(ks), 20000):
        kk, tt = ks[lo : lo + 20000], ts[lo : lo + 20000]
        absorb(np.take_along_axis(rep_tables[kk], perms[tt], axis=1), rep_dens[kk])
    n_cross = 0
    for k in nonlocal_idx:
        neg_t = np.flatnonzero(S_rep[k] < 0)
        if neg_t.size == 0:
            continue
        E, Eden = edge_tables[k]
        if len(E) == 0:
            continue
        assert _arr_max_abs_i64(E) < (1 << 30)
        for lo_t in range(0, neg_t.size, 256):
            sub_t = neg_t[lo_t : lo_t + 256]
            S_end = E @ Om[sub_t].T
            ee, tt = np.nonzero(S_end > 0)
            for lo in range(0, len(ee), 20000):
                e_i, t_i = ee[lo : lo + 20000], tt[lo : lo + 20000]
                s_w = S_rep[k, sub_t[t_i]]
                s_u = S_end[e_i, t_i]
                assert _arr_max_abs_i64(s_w) < (1 << 31) and _arr_max_abs_i64(s_u) < (1 << 31)
                tabs = s_u[:, None] * rep_tables[k][None, :] - s_w[:, None] * E[e_i]
                dens = s_u * rep_dens[k] - s_w * Eden[e_i]
                absorb(np.take_along_axis(tabs, perms[sub_t[t_i]], axis=1), dens)
                n_cross += len(e_i)
    ENGINE_STATS["slice_crossing_events"] += n_cross
    return out


class OuterSlicer:
    """Outer vertices of the facets of a face (or of the polytope) from one slicing step."""

    def __init__(
        self,
        eng: ExactEngineGeneral,
        tm: TableMaps,
        chain: list,
        keep: np.ndarray,
        rep_tables: np.ndarray,
        rep_dens: np.ndarray,
        rep_local: np.ndarray,
        edge_source,
        vertex_tables: np.ndarray,
        group_tables: np.ndarray | None,
        group_vertices: np.ndarray | None,
    ):
        self.eng = eng
        self.tm = tm
        self.chain = chain
        self.keep = keep
        self.rep_tables = rep_tables
        self.rep_dens = rep_dens
        self.rep_local = rep_local
        self.nonlocal_idx = [int(i) for i in np.flatnonzero(~rep_local)]
        self._edge_source = edge_source
        self._edges: dict | None = None
        self.vertex_tables = vertex_tables
        self.group_tables = group_tables
        self.group_vertices = group_vertices
        self._perm_star: np.ndarray | None = None
        self._generators: list | None = None

    def edges(self) -> dict:
        if self._edges is None:
            self._edges = self._edge_source()
        return self._edges

    def _explicit_group(self) -> np.ndarray:
        """Table permutations g_t with g_t(vertex i) = vertex group_vertices[t][i] (checked exactly)."""
        if self._perm_star is None:
            self._perm_star = orient_group_tables(self.vertex_tables, self.group_tables, self.group_vertices)
        return self._perm_star

    def _orbit_perms(self, inc: np.ndarray) -> np.ndarray | None:
        """Table permutations g_t such that {p : g_t p in Psi} runs once over the orbit of Psi."""
        inc_b = np.asarray(inc, dtype=np.uint8)
        if self.group_tables is not None:
            perms = self._explicit_group()
            images = inc_b[self.group_vertices.astype(np.int64)]
            _, first = np.unique(images, axis=0, return_index=True)
            return perms[np.sort(first)]
        # Whole relabelling group: breadth-first search over the orbit with generators.
        if self._generators is None:
            VT = self.vertex_tables
            index = {VT[i].tobytes(): i for i in range(len(VT))}
            gens = []
            for g in self.tm.generators():
                gens.append((g, np.array([index[VT[i][g].tobytes()] for i in range(len(VT))], dtype=np.int64)))
            self._generators = gens
        n, M = self.vertex_tables.shape
        perms = [np.arange(M, dtype=np.int64)]
        vperms = [np.arange(n, dtype=np.int64)]
        seen = {inc_b.tobytes()}
        head = 0
        while head < len(perms):
            pi, vp = perms[head], vperms[head]
            head += 1
            for g_cell, g_v in self._generators:
                # Apply the generator first and the stored element second: the image mask of the new
                # element is then the stored mask permuted by the generator, so the search over masks
                # is a search over the orbit.
                vp2 = vp[g_v]
                key = inc_b[vp2].tobytes()
                if key not in seen:
                    seen.add(key)
                    perms.append(g_cell[pi])
                    vperms.append(vp2)
                    if len(perms) > SLICING["max_images"]:
                        return None
        return np.array(perms, dtype=np.int64)

    def child_vertices(
        self,
        c_parent,
        b_parent: int,
        inc_parent: np.ndarray,
        j_drop: int,
        V_child: np.ndarray,
        A_pos_child: np.ndarray,
        H_pos_child: np.ndarray,
        expected_images: int | None = None,
    ):
        """Orbit representatives of the outer vertices of the facet c . p <= b of this face.

        Returns ({key: (p_num, p_den, zero mask, stabiliser order, is vertex of the facet)}, child slicer
        factory) or None when the orbit of the facet is too large for slicing.
        """
        tm = self.tm
        t0 = time.time()
        c_full = [0] * tm.D
        for pos, col in enumerate(self.keep):
            c_full[int(col)] = int(c_parent[pos])
        omega = tm.slack_weights(c_full, b_parent)
        sl = self.vertex_tables @ omega
        assert int(sl.min()) >= 0 and np.array_equal(sl == 0, np.asarray(inc_parent).astype(bool)), (
            "Slack weights do not reproduce the facet"
        )
        perms = self._orbit_perms(inc_parent)
        if perms is None:
            return None
        if expected_images is not None:
            assert len(perms) == expected_images, f"Orbit of the facet has {expected_images} members, found {len(perms)}"
        # Each image is the facet {p : g_t p in Psi}; check it on the vertices of the parent.
        for t in (0, len(perms) // 2, len(perms) - 1):
            om_t = np.empty_like(omega)
            om_t[perms[t]] = omega
            assert int((self.vertex_tables @ om_t).min()) >= 0
        events = slice_events(self.rep_tables, self.rep_dens, self.nonlocal_idx, self.edges(), perms, omega)
        keep_child = np.array([col for pos, col in enumerate(self.keep) if pos != j_drop], dtype=np.int64)
        M = tm.M
        n_words = max(1, (M + 63) >> 6)
        nonzero_child = np.array([any(int(x) != 0 for x in A_pos_child[i]) for i in range(M)], dtype=bool)
        local_set = {tuple(int(x) for x in V_child[i]) for i in range(len(V_child))}
        out: dict = {}
        tabs = []
        dens = []
        local = []
        for table, den in events.values():
            assert int(table @ omega) == 0
            z_mask = ((table == 0) & nonzero_child).astype(np.int8)
            key, stab = self.eng.canon_subgroup(inc_to_z(z_mask, n_words), H_pos_child, M)
            if key in out:
                continue
            p_full = tm.S @ table
            pn = [int(x) for x in p_full[keep_child]]
            g = int(den)
            for x in pn:
                g = math.gcd(g, abs(x))
            pn_t = tuple(x // g for x in pn)
            pd = int(den) // g
            is_loc = pd == 1 and pn_t in local_set
            out[key] = (pn_t, pd, z_mask, int(stab), bool(is_loc))
            tabs.append(table)
            dens.append(int(den))
            local.append(is_loc)
        ENGINE_STATS["slice_calls"] += 1
        ENGINE_STATS["slice_images"] += int(len(perms))
        ENGINE_STATS["slice_vertex_orbits"] += len(out)
        info = {"images": int(len(perms)), "events": int(len(events)), "orbits": int(len(out)), "sec": time.time() - t0}
        child_chain = self.chain + [(tuple(int(x) for x in c_parent), int(b_parent), int(j_drop))]
        packed = (np.array(tabs, dtype=np.int64), np.array(dens, dtype=np.int64), np.array(local, dtype=bool))
        return out, (child_chain, keep_child, packed), info


# ---------------------------------------------------------------------------------------------
# Reuse of the facet lists of sub-faces inside one class
# ---------------------------------------------------------------------------------------------
#
# Inside the expansion of a facet F of the polytope, the same sub-face (up to the group H_F of F)
# is reached through many chains of faces.  Its complete facet list is stored once, as vertex
# sets of F with the table weights of their inequalities, under the H_F-canonical form of the
# sub-face.  A later occurrence g(Phi_0) = Phi is served by carrying the stored list over with
# g and then with the whole stabiliser of Phi in H_F (which contains every group modulo which
# the stored list was complete), and reducing modulo the group in use at that point.


def orient_group_tables(vertex_tables: np.ndarray, group_tables: np.ndarray, group_vertices: np.ndarray) -> np.ndarray:
    """Table permutations g_t (new = old[g_t]) with g_t(vertex i) = vertex group_vertices[t][i], checked exactly."""
    gt = group_tables.astype(np.int64)
    gv = group_vertices.astype(np.int64)
    if all(np.array_equal(vertex_tables[:, gt[t]], vertex_tables[gv[t]]) for t in range(len(gt))):
        return gt
    inv = np.empty_like(gt)
    inv[np.arange(len(gt))[:, None], gt] = np.arange(gt.shape[1])[None, :]
    assert all(np.array_equal(vertex_tables[:, inv[t]], vertex_tables[gv[t]]) for t in range(len(gt))), (
        "Vertex and table actions of the group do not match"
    )
    return inv


def full_stabiliser_of_face(eng: ExactEngineGeneral, tm: TableMaps, global_idx: np.ndarray):
    """Stabiliser of a face (a set of deterministic vertices) in the whole relabelling group.

    Returns (permutations of the vertices of the face, permutations of the table entries).  Every
    element maps the face, its affine hull and the no-signalling polytope to themselves, so it is a
    symmetry of the face and of its outer polytope.
    """
    X, Y, A, B = tm.scenario
    mask = np.zeros((A**X) * (B**Y), dtype=np.int8)
    mask[global_idx] = 1
    _, stab, _ = eng.canon_facet(mask, X, Y, A, B)
    K_glob_v, K_pos = eng.build_stabilizer(mask, X, Y, A, B, stab)
    return restrict_inv_perms_u16(K_glob_v, global_idx), K_pos


def images_under_group(
    tm: TableMaps,
    chain: list,
    keep: np.ndarray,
    vertex_tables: np.ndarray,
    perm_star: np.ndarray,
    group_vertices: np.ndarray,
    rc,
    rb: int,
    inc: np.ndarray,
) -> list:
    """All images of one facet of a face under a group of the face, as (c, b, incidence) in face coordinates.

    Each image inequality is checked exactly on the vertices of the face (valid, tight on the image).
    """
    c_full = [0] * tm.D
    for pos, col in enumerate(keep):
        c_full[int(col)] = int(rc[pos])
    omega = tm.slack_weights(c_full, rb)
    masks = np.asarray(inc, dtype=np.uint8)[group_vertices.astype(np.int64)]
    _, first = np.unique(masks, axis=0, return_index=True)
    out = []
    for t in np.sort(first):
        om_t = np.empty_like(omega)
        om_t[perm_star[t]] = omega  # slack of the image {p : g_t p in the facet}
        slack = vertex_tables @ om_t
        assert int(slack.min()) >= 0 and np.array_equal(slack == 0, masks[t].astype(bool)), (
            "Image of a facet under the stabiliser is not cut out by the carried inequality"
        )
        c_t, b_t = _ineq_in_face_coords(tm, chain, om_t)
        out.append((c_t, b_t, masks[t].astype(np.int8)))
    return out


def _face_mask_in_top(ctx: dict, m_f: int) -> np.ndarray:
    m_top = ctx["top"]["H_v"].shape[1]
    mask = np.zeros(m_top, dtype=np.uint8)
    mask[ctx["top_idx"]] = 1
    assert int(mask.sum()) == m_f
    return mask


def _face_cache_key(eng: ExactEngineGeneral, ctx: dict, mask: np.ndarray):
    top = ctx["top"]
    m_top = top["H_v"].shape[1]
    key, _ = eng.canon_subgroup(inc_to_z(mask, max(1, (m_top + 63) >> 6)), top["H_v_u16"], m_top)
    return (int(mask.sum()), key)


def _ineq_in_face_coords(tm: TableMaps, chain: list, omega: np.ndarray) -> tuple[tuple[int, ...], int]:
    """Primitive inequality (c, b) in the reduced coordinates of a face from table weights."""
    cur_c = [int(x) for x in (omega @ tm.A_pos)]
    cur_b = int(omega @ tm.b_pos)
    for c, b, j in chain:
        cj = int(c[j])
        acj = abs(cj)
        sg = 1 if cj > 0 else -1
        fac = sg * cur_c[j]
        cur_b = acj * cur_b - fac * int(b)
        cur_c = [acj * cur_c[k] - fac * int(c[k]) for k in range(len(cur_c)) if k != j]
    g = abs(cur_b)
    for x in cur_c:
        g = math.gcd(g, abs(x))
    assert g > 0
    return tuple(x // g for x in cur_c), cur_b // g


def face_cache_store(eng: ExactEngineGeneral, ctx: dict, m_f: int, orbits: list) -> None:
    top = ctx["top"]
    tm = ctx["tm"]
    keep = ctx["keep"]
    top_idx = ctx["top_idx"]
    mask = _face_mask_in_top(ctx, m_f)
    key = _face_cache_key(eng, ctx, mask)
    if key in top["cache"]:
        return
    recs = []
    m_top = len(mask)
    for rc, rb, inc, _ in orbits:
        fm = np.zeros(m_top, dtype=np.uint8)
        fm[top_idx[np.flatnonzero(inc)]] = 1
        c_full = [0] * tm.D
        for pos, col in enumerate(keep):
            c_full[int(col)] = int(rc[pos])
        recs.append((fm, tm.slack_weights(c_full, rb)))
    top["cache"][key] = (mask, recs)
    ENGINE_STATS["face_cache_stores"] += 1


def face_cache_lookup(eng: ExactEngineGeneral, ctx: dict, m_f: int, H_v: np.ndarray):
    """Stored facet list of an equivalent sub-face, carried over to this face (or None)."""
    top = ctx["top"]
    mask = _face_mask_in_top(ctx, m_f)
    key = _face_cache_key(eng, ctx, mask)
    entry = top["cache"].get(key)
    if entry is None:
        return None
    rep_mask, recs = entry
    Hs = top["H_v"]
    pistar = top["pistar"]
    VT = top["vertex_tables"]
    top_idx = ctx["top_idx"]
    images = mask[Hs]
    hit = np.flatnonzero((images == rep_mask[None, :]).all(axis=1))
    assert hit.size > 0, "Canonical forms agree but no group element carries the stored face over"
    t = int(hit[0])
    stab_idx = np.flatnonzero((images == mask[None, :]).all(axis=1))
    n_words_v = max(1, (m_f + 63) >> 6)
    tm = ctx["tm"]
    chain = ctx["chain"]
    m_top = len(mask)
    out: dict = {}
    seen_masks: set = set()
    for fm, omega in recs:
        fm1 = np.empty(m_top, dtype=np.uint8)
        fm1[Hs[t]] = fm
        om1 = omega[pistar[t]]
        for s_i in stab_idx:
            fm2 = np.empty(m_top, dtype=np.uint8)
            fm2[Hs[s_i]] = fm1
            kb = fm2.tobytes()
            if kb in seen_masks:
                continue
            seen_masks.add(kb)
            inc = fm2[top_idx]
            assert int(inc.sum()) == int(fm.sum()), "Carried facet leaves the face"
            rk, rs = eng.canon_subgroup(inc_to_z(inc, n_words_v), H_v, m_f)
            if rk in out:
                continue
            om2 = om1[pistar[s_i]]
            slack = VT[top_idx] @ om2
            assert int(slack.min()) >= 0 and np.array_equal(slack == 0, inc.astype(bool)), (
                "Carried inequality does not cut out the carried facet"
            )
            rc, rb = _ineq_in_face_coords(tm, chain, om2)
            out[rk] = (rc, rb, inc.astype(np.int8), int(rs))
    ENGINE_STATS["face_cache_hits"] += 1
    return list(out.values())


# ---------------------------------------------------------------------------------------------
# (e) Facets of a face from a facet of the polytope whose ridges are all known
# ---------------------------------------------------------------------------------------------
#
# Let P be a polytope with facets R_1, ..., R_n and Phi a proper face of P.  Every R_i that does
# not contain Phi meets it in a proper face of Phi, and every proper face of Phi lies in such an
# intersection (a face is the intersection of the facets through it, and one of those misses
# Phi).  So the facets of Phi are exactly the inclusion-maximal sets among V(Phi) & V(R_i).  With
# P a facet of the Bell polytope whose ridges have all been enumerated ("container"), this lists
# the facets of any face inside P without a double description and without a recursion.


def _group_closure(gens: list) -> np.ndarray:
    """All elements of the group generated by table permutations (first a, then g: a[g])."""
    ident = np.arange(len(gens[0]), dtype=np.int64)
    seen = {ident.tobytes()}
    elems = [ident]
    frontier = [ident]
    while frontier:
        nxt = []
        for e in frontier:
            for g in gens:
                h = e[g]
                kb = h.tobytes()
                if kb not in seen:
                    seen.add(kb)
                    elems.append(h)
                    nxt.append(h)
        frontier = nxt
    return np.array(elems, dtype=np.int64)


class RelabellingTransport:
    """Finds a relabelling that carries a class representative onto a given facet of its class.

    A deterministic vertex is a pair (strategy of Alice, strategy of Bob); a relabelling that does
    not exchange the parties acts on the two indices separately, so the search runs over the
    smaller party group and resolves the other one row by row.
    """

    def __init__(self, tm: TableMaps, vertex_tables: np.ndarray):
        X, Y, A, B = tm.scenario
        self.tm = tm
        self.VT = np.ascontiguousarray(vertex_tables, dtype=np.int64)
        n_all = len(self.VT)
        n_a, n_b = A**X, B**Y
        assert n_all == n_a * n_b
        w_a = np.zeros(tm.M, dtype=np.int64)
        w_b = np.zeros(tm.M, dtype=np.int64)
        for x in range(X):
            for a in range(A):
                for b in range(B):
                    w_a[tm.cell[(x, 0, a, b)]] += a * A**x
        for y in range(Y):
            for b in range(B):
                for a in range(A):
                    w_b[tm.cell[(0, y, a, b)]] += b * B**y
        self.w_a, self.w_b = w_a, w_b
        self.alpha = self.VT @ w_a
        self.beta = self.VT @ w_b
        vid = np.full((n_a, n_b), -1, dtype=np.int64)
        vid[self.alpha, self.beta] = np.arange(n_all)
        assert int(vid.min()) >= 0, "Vertices are not indexed by pairs of strategies"
        self.vid = vid
        gens = tm.generators()
        k_a = (X - 1) + X * (A - 1)
        k_b = (Y - 1) + Y * (B - 1)
        self.GA_tab = _group_closure(gens[:k_a])
        self.GB_tab = _group_closure(gens[k_a : k_a + k_b])
        assert len(self.GA_tab) == math.factorial(X) * math.factorial(A) ** X
        assert len(self.GB_tab) == math.factorial(Y) * math.factorial(B) ** Y
        self.GA = self._action(self.GA_tab, vid[:, 0], w_a)
        self.GB = self._action(self.GB_tab, vid[0, :], w_b)
        # Elements applied before the product search: the identity, and the exchange of the parties.
        self.pre = [(np.arange(n_all, dtype=np.int64), np.arange(tm.M, dtype=np.int64))]
        if len(gens) > k_a + k_b:
            sw = gens[k_a + k_b]
            img = self.VT[:, sw]
            self.pre.append((vid[img @ w_a, img @ w_b], sw.astype(np.int64)))

    def _action(self, tabs: np.ndarray, reps: np.ndarray, w: np.ndarray) -> np.ndarray:
        """Strategy index of the image of every strategy under every group element."""
        tables = self.VT[reps]
        out = np.empty((len(tabs), len(reps)), dtype=np.int64)
        step = max(1, 2_000_000 // (len(reps) * self.tm.M))
        for s in range(0, len(tabs), step):
            blk = tabs[s : s + step]
            out[s : s + step] = (tables[:, blk] @ w).T
        return out

    @staticmethod
    def _search(m_rep: np.ndarray, m_tgt: np.ndarray, g_loop: np.ndarray, g_rows: np.ndarray):
        """(i, j) with m_tgt[g_rows[j][r], g_loop[i][c]] == m_rep[r, c] for all r, c, or None."""
        n_cols = m_rep.shape[1]
        assert n_cols <= 62
        wts = np.int64(1) << np.arange(n_cols, dtype=np.int64)
        t_codes = m_tgt @ wts
        t_sorted = np.sort(t_codes)
        for i in range(len(g_loop)):
            m1 = np.empty_like(m_rep)
            m1[:, g_loop[i]] = m_rep
            codes = m1 @ wts
            if not np.array_equal(np.sort(codes), t_sorted):
                continue
            cand = np.arange(len(g_rows))
            for r in range(m_rep.shape[0]):
                cand = cand[t_codes[g_rows[cand, r]] == codes[r]]
                if cand.size == 0:
                    break
            if cand.size:
                return i, int(cand[0])
        return None

    def find(self, rep_inc: np.ndarray, target_inc: np.ndarray):
        """(gv, gt) of a relabelling g with g(rep) = target: target[gv[i]] == rep[i], and the table of
        the vertex gv[i] is the table of the vertex i with its entries permuted by gt."""
        rep_inc = np.asarray(rep_inc, dtype=np.int64)
        target_inc = np.asarray(target_inc, dtype=np.int64)
        m_tgt = target_inc[self.vid]
        for pre_v, pre_t in self.pre:
            rep2 = np.empty_like(rep_inc)
            rep2[pre_v] = rep_inc
            m_rep = rep2[self.vid]
            if len(self.GB) <= len(self.GA):
                hit = self._search(m_rep, m_tgt, self.GB, self.GA)
                e_b, e_a = hit if hit is not None else (None, None)
            else:
                hit = self._search(m_rep.T, m_tgt.T, self.GA, self.GB)
                e_a, e_b = hit if hit is not None else (None, None)
            if hit is None:
                continue
            gv2 = self.vid[self.GA[e_a][self.alpha], self.GB[e_b][self.beta]]
            gt2 = self.GA_tab[e_a][self.GB_tab[e_b]]
            gv = gv2[pre_v]
            gt = pre_t[gt2]
            assert np.array_equal(self.VT[:, gt], self.VT[gv]), "Vertex and table action of a relabelling differ"
            assert np.array_equal(target_inc[gv], rep_inc), "The relabelling does not carry the facet over"
            return gv, gt
        raise AssertionError("No relabelling carries the class representative to the facet")


def maximal_intersections(masks: np.ndarray, phi_idx: np.ndarray, need: int) -> np.ndarray:
    """Rows i of `masks` (vertex sets of all facets R_i of a polytope P) such that Phi & R_i is a
    facet of the face Phi of P, one row per facet of Phi.

    These are the inclusion-maximal sets among the intersections with the facets that do not
    contain Phi; `need` is a lower bound of the number of vertices of a facet of Phi.
    """
    inter = np.ascontiguousarray(masks[:, phi_idx])
    counts = inter.sum(axis=1, dtype=np.int64)
    m_phi = len(phi_idx)
    assert int((counts == m_phi).sum()) >= 1, "The face does not lie in a facet of the container"
    cand = np.flatnonzero((counts >= need) & (counts < m_phi))
    if cand.size == 0:
        return cand
    cand = cand[np.argsort(-counts[cand], kind="stable")]
    cnt = counts[cand]
    bits = np.packbits(inter[cand], axis=1)
    pad = (-bits.shape[1]) % 8
    if pad:
        bits = np.concatenate([bits, np.zeros((bits.shape[0], pad), dtype=np.uint8)], axis=1)
    words = np.ascontiguousarray(bits).view(np.uint64)
    n_words = words.shape[1]
    kept_rows: list = []
    kept = np.empty((0, n_words), dtype=np.uint64)
    start = 0
    while start < len(cand):
        stop = start
        while stop < len(cand) and cnt[stop] == cnt[start]:
            stop += 1
        # sets of one size are compared with the maximal sets of larger size found so far
        _, first = np.unique(words[start:stop], axis=0, return_index=True)
        rows = np.sort(first) + start
        if kept.shape[0]:
            is_max = np.ones(len(rows), dtype=bool)
            step = max(1, 4_000_000 // (kept.shape[0] * n_words))
            for s in range(0, len(rows), step):
                sub = words[rows[s : s + step]]
                inside = ((sub[:, None, :] & ~kept[None, :, :]) == 0).all(axis=2).any(axis=1)
                is_max[s : s + step] = ~inside
            rows = rows[is_max]
        if rows.size:
            kept_rows.extend(int(i) for i in rows)
            kept = np.concatenate([kept, words[rows]], axis=0)
        start = stop
    return cand[np.array(kept_rows, dtype=np.int64)]


def facets_inside_container(cont: tuple, phi_idx: np.ndarray, need: int) -> tuple[np.ndarray, np.ndarray]:
    """All facets of the face with vertex set phi_idx, a face of the container facet.

    `cont` = (vertex sets of all ridges of the container, their table weights before the
    relabelling, table permutation of the relabelling).  Returns (table weights, incidence over
    phi_idx), one row per facet; the caller checks every row exactly on the vertices of the face.
    """
    masks_t, omegas, gt = cont
    rows = maximal_intersections(masks_t, phi_idx, need)
    return omegas[rows][:, gt], masks_t[rows][:, phi_idx]


class RidgeStore:
    """Complete ridge lists of expanded class representatives (vertex sets and table weights)."""

    def __init__(self, folder: Path | None):
        self.folder = folder
        self.mem: dict = {}
        if folder is not None:
            folder.mkdir(parents=True, exist_ok=True)

    def put(self, kid: str, rep_inc: np.ndarray, masks: np.ndarray, omegas: np.ndarray) -> None:
        rep_u8 = np.asarray(rep_inc, dtype=np.uint8)
        packed = np.packbits(np.asarray(masks, dtype=np.uint8), axis=1)
        om = np.asarray(omegas, dtype=np.int64)
        self.mem[kid] = (rep_u8, packed, om)
        if self.folder is not None:
            tmp = self.folder / f"{kid}.tmp.npz"
            np.savez_compressed(tmp, rep=rep_u8, masks=packed, omegas=om)
            os.replace(tmp, self.folder / f"{kid}.npz")

    def get(self, kid: str):
        if kid not in self.mem and self.folder is not None:
            path = self.folder / f"{kid}.npz"
            if path.exists():
                with np.load(path) as z:
                    self.mem[kid] = (z["rep"], z["masks"], z["omegas"])
        ent = self.mem.get(kid)
        if ent is None:
            return None
        rep_u8, packed, om = ent
        return rep_u8, np.unpackbits(packed, axis=1, count=len(rep_u8)), om


class FaceBusy(Exception):
    """Another process of the proof is expanding an equivalent face right now."""


class SharedFaceCache:
    """Complete facet lists of faces that were expanded by the bypass, kept for every later face
    that is equivalent to one of them under the whole relabelling group: in files next to the
    checkpoints (shared by all processes of a proof), or in memory when there is no checkpoint.

    A stored list is complete modulo a subgroup of the stabiliser of its face.  For a new face it
    is carried over by a relabelling and then by the whole stabiliser of the new face, and every
    carried inequality is checked exactly on the vertices of that face.
    """

    def __init__(self, eng: ExactEngineGeneral, tm: TableMaps, vertex_tables: np.ndarray, folder: Path | None):
        self.eng = eng
        self.tm = tm
        self.VT = np.ascontiguousarray(vertex_tables, dtype=np.int64)
        self.folder = folder
        self.mem: dict = {}
        self.transport: RelabellingTransport | None = None
        if folder is not None:
            folder.mkdir(parents=True, exist_ok=True)

    def face_id(self, ctx: dict) -> tuple:
        mask = np.zeros(len(self.VT), dtype=np.int8)
        mask[ctx["global_idx"]] = 1
        X, Y, A, B = self.tm.scenario
        key, stab, _ = self.eng.canon_facet(mask, X, Y, A, B)
        return class_key_id(key), int(stab), mask

    def _has(self, kid: str) -> bool:
        return kid in self.mem or (self.folder is not None and (self.folder / f"{kid}.npz").exists())

    def busy(self, kid: str) -> bool:
        """True when another live process holds the lock of the face."""
        if self.folder is None:
            return False
        try:
            owner = int((self.folder / f"{kid}.lock").read_text() or "0")
        except (FileNotFoundError, ValueError):
            return False
        if owner <= 0 or owner == os.getpid():
            return False
        try:
            os.kill(owner, 0)
        except OSError:
            return False
        return True

    def claim(self, kid: str, wait: bool = True) -> bool:
        """True when this process should expand the face; False when another process stored it meanwhile.
        With wait=False a face that another live process is expanding raises FaceBusy instead of waiting."""
        if self.folder is None:
            return True
        lock = self.folder / f"{kid}.lock"
        t_w = time.time()
        while True:
            if self._has(kid):
                return False
            try:
                fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, str(os.getpid()).encode())
                os.close(fd)
                return True
            except FileExistsError:
                try:
                    owner = int(lock.read_text() or "0")
                    age = time.time() - lock.stat().st_mtime
                except (FileNotFoundError, ValueError):
                    continue
                alive = owner > 0
                if alive:
                    try:
                        os.kill(owner, 0)
                    except OSError:
                        alive = False
                if not alive or age > 3600 or time.time() - t_w > 2400:
                    lock.unlink(missing_ok=True)  # the owner is gone, or the wait was long enough
                    continue
                if not wait:
                    raise FaceBusy(kid)
                time.sleep(5)

    def release(self, kid: str) -> None:
        if self.folder is not None:
            (self.folder / f"{kid}.lock").unlink(missing_ok=True)

    def store(self, ctx: dict, face: tuple, orbits: list) -> None:
        kid, _, mask = face
        if self._has(kid):
            return
        gidx = ctx["global_idx"]
        fm = np.zeros((len(orbits), len(self.VT)), dtype=np.uint8)
        om = np.zeros((len(orbits), self.tm.M), dtype=np.int64)
        for i, (rc, rb, inc, _) in enumerate(orbits):
            fm[i, gidx[np.flatnonzero(inc)]] = 1
            c_full = [0] * self.tm.D
            for pos, col in enumerate(ctx["keep"]):
                c_full[int(col)] = int(rc[pos])
            om[i] = self.tm.slack_weights(c_full, rb)
        packed = np.packbits(fm, axis=1)
        if self.folder is None:
            self.mem[kid] = (mask.astype(np.uint8), packed, om)
        else:
            tmp = self.folder / f"{kid}.{os.getpid()}.tmp.npz"
            np.savez_compressed(tmp, rep=mask.astype(np.uint8), masks=packed, omegas=om)
            os.replace(tmp, self.folder / f"{kid}.npz")
        ENGINE_STATS["shared_cache_stores"] += 1

    def lookup(self, ctx: dict, face: tuple, H_v: np.ndarray, m_f: int):
        kid, stab, mask = face
        if kid in self.mem:
            rep, packed, om = self.mem[kid]
        elif self.folder is not None and (self.folder / f"{kid}.npz").exists():
            with np.load(self.folder / f"{kid}.npz") as z:
                rep, packed, om = z["rep"], z["masks"], z["omegas"]
        else:
            return None
        n_all = len(self.VT)
        fm = np.unpackbits(packed, axis=1, count=n_all)
        if self.transport is None:
            self.transport = RelabellingTransport(self.tm, self.VT)
        gv, gt = self.transport.find(rep, mask)
        fm1 = np.empty_like(fm)
        fm1[:, gv] = fm
        om1 = om[:, gt]
        X, Y, A, B = self.tm.scenario
        K_v, K_pos = self.eng.build_stabilizer(mask, X, Y, A, B, stab)
        K_v = K_v.astype(np.int64)
        star = orient_group_tables(self.VT, K_pos, K_v)
        gidx = ctx["global_idx"]
        VT_f = self.VT[gidx]
        n_words = max(1, (m_f + 63) >> 6)
        out: dict = {}
        seen: set = set()
        for k in range(len(K_v)):
            images = fm1[:, K_v[k]][:, gidx]  # every stored facet under one element of the stabiliser
            for i in range(len(images)):
                kb = np.packbits(images[i]).tobytes()
                if kb in seen:
                    continue
                seen.add(kb)
                inc = images[i].astype(np.int8)
                rk, rs = self.eng.canon_subgroup(inc_to_z(inc, n_words), H_v, m_f)
                if rk in out:
                    continue
                om2 = np.empty_like(om1[i])
                om2[star[k]] = om1[i]
                slack = VT_f @ om2
                assert int(slack.min()) >= 0 and np.array_equal(slack == 0, inc.astype(bool)), (
                    "A facet from the shared cache is not cut out by the carried inequality"
                )
                rc, rb = _ineq_in_face_coords(self.tm, ctx["chain"], om2)
                out[rk] = (rc, rb, inc, int(rs))
        ENGINE_STATS["shared_cache_hits"] += 1
        return list(out.values())


# ---------------------------------------------------------------------------------------------
# Recursive no-signalling bypass on a face, with the cone fallback
# ---------------------------------------------------------------------------------------------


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
    balinski: bool = True,
    tangent_dd_time: float = 60.0,
    tangent_dd_time_sym: float = 4.0,
    tangent_dd_max_rays: int = 250000,
    force_cone_fallback: bool = False,
    cross_check: bool = False,
    slice_ctx: dict | None = None,
):
    """All H_v-orbits of facets of the face conv(V_face), bypassing its positivity facets.

    Let NS_F = {p : A_pos_face p <= b_pos_face}.  A set K of non-positivity facets that is closed
    under ridge adjacency among non-positivity facets is complete as soon as every vertex of NS_F
    outside the face violates a member of K: the facets visible from such a vertex are all
    non-positivity facets and form a connected set, and every non-positivity facet is visible
    from some vertex of NS_F.
    """
    if deadline is not None and time.time() > deadline:
        raise TimeoutError("Deadline exceeded inside expand_face_ns_bypass")

    m_f, dim_f = V_face.shape
    n_sym = H_v.shape[0]
    M = len(A_pos_face)
    n_words_v = max(1, (m_f + 63) >> 6)
    n_words_pos = max(1, (M + 63) >> 6)

    use_cache = (
        slice_ctx is not None
        and slice_ctx.get("top") is not None
        and SLICING["cache"]
        and depth >= 3
        and m_f >= SLICING["cache_min_vertices"]
    )
    cached_orbits = face_cache_lookup(eng, slice_ctx, m_f, H_v) if use_cache else None
    if cached_orbits is not None and not cross_check:
        return cached_orbits, {"method": f"reused_d{depth}", "max_depth": depth, "n_orbits": int(len(cached_orbits))}

    # A large face may have been expanded by the bypass before, in this class, in another class or by
    # another process of the proof; that is looked up before any double description is tried.
    shared = slice_ctx.get("shared_cache") if slice_ctx is not None else None
    shared_face = None
    shared_orbits = None
    claimed = False
    if shared is not None and depth >= 2 and slice_ctx.get("global_idx") is not None:
        if m_f >= SLICING["cache_min_vertices"]:
            shared_face = shared.face_id(slice_ctx)
            shared_orbits = shared.lookup(slice_ctx, shared_face, H_v, m_f)
            if shared_orbits is None and not cross_check and shared.busy(shared_face[0]):
                # Another process is expanding an equivalent face by the bypass, so the double description
                # did not finish there: wait for its list (or let the caller take other work first).
                claimed = shared.claim(shared_face[0], wait=not slice_ctx.get("shared_nowait", False))
                if claimed:
                    skip_initial_dd = True  # the other process gave up; this one continues with the bypass
                else:
                    shared_orbits = shared.lookup(slice_ctx, shared_face, H_v, m_f)
            if shared_orbits is not None and not cross_check:
                return shared_orbits, {"method": f"shared_d{depth}", "max_depth": depth, "n_orbits": int(len(shared_orbits))}

    too_big_for_dd = (
        depth >= 3 and DD_POLICY["sub_skip_vertices"] is not None and m_f >= DD_POLICY["sub_skip_vertices"]
    ) or (depth == 2 and DD_POLICY["d2_skip_vertices"] is not None and m_f >= DD_POLICY["d2_skip_vertices"])
    if not skip_initial_dd and depth > DD_POLICY["force_bypass_depth"] and not too_big_for_dd:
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
        if depth >= 2 and DD_POLICY["sub_time"] is not None:
            tlim = max(tlim, float(DD_POLICY["sub_time"]))
        if depth == 2 and DD_POLICY["d2_time"] is not None:
            tlim = max(tlim, float(DD_POLICY["d2_time"]))
        if depth >= 2 and DD_POLICY["sub_cap"] is not None:
            cap = max(cap, int(DD_POLICY["sub_cap"]))
        if deadline is not None:
            tlim = min(tlim, max(0.5, deadline - time.time()))
        t_dd0 = time.time()
        st, rcs, rbs, rzs, peak = dd_facets_escalating(eng, V_face, cap, tlim)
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
            if use_cache and cached_orbits is None and time.time() - t_dd0 >= SLICING["cache_dd_min_sec"]:
                face_cache_store(eng, slice_ctx, m_f, list(orbits.values()))  # an expensive list is kept for reuse
            if cached_orbits is not None:
                fresh = set(orbits)
                reused = {eng.canon_subgroup(inc_to_z(o[2], n_words_v), H_v, m_f)[0] for o in cached_orbits}
                assert fresh == reused, f"Reused facet list has {len(reused)} orbits, double description {len(fresh)}"
                ENGINE_STATS["face_cache_cross_checks"] += 1
            if shared_orbits is not None:
                fresh = set(orbits)
                reused = {eng.canon_subgroup(inc_to_z(o[2], n_words_v), H_v, m_f)[0] for o in shared_orbits}
                assert fresh == reused, f"Shared cache gives {len(reused)} facet orbits, double description {len(fresh)}"
                ENGINE_STATS["shared_cache_cross_checks"] += 1
            return list(orbits.values()), {
                "method": f"direct_dd_d{depth}",
                "max_depth": depth,
                "n_facets_raw": int(len(rcs)),
                "n_orbits": int(len(orbits)),
                "peak_rays": int(peak),
            }

    # The double description did not finish (or was not tried): the face goes through the bypass unless
    # its list is in the shared cache by now.
    if shared is not None and depth >= 2 and slice_ctx.get("global_idx") is not None:
        if shared_face is None:
            shared_face = shared.face_id(slice_ctx)
        if shared_orbits is None:
            shared_orbits = shared.lookup(slice_ctx, shared_face, H_v, m_f)
        if shared_orbits is None and not cross_check and not claimed:
            claimed = shared.claim(shared_face[0], wait=not slice_ctx.get("shared_nowait", False))
            if not claimed:
                shared_orbits = shared.lookup(slice_ctx, shared_face, H_v, m_f)
        if shared_orbits is not None and not cross_check:
            return shared_orbits, {"method": f"shared_d{depth}", "max_depth": depth, "n_orbits": int(len(shared_orbits))}

    t_ns0 = time.time()
    prog = {
        "depth": depth,
        "n_vertices": m_f,
        "dimension": dim_f,
        "group_order": n_sym,
        "stage": "outer_vertices",
        "outer_orbits_found": 1,
        "outer_orbits_expanded": 0,
        "cone_fallbacks": 0,
        "ridge_orbits_known": 0,
        "ridge_orbits_expanded": 0,
        "started": t_ns0,
    }
    PROGRESS_STACK.append(prog)
    try:
        result = _expand_face_ns_bypass_body(
            eng, V_face, A_pos_face, b_pos_face, H_v, H_pos, depth, direct_dd_time, direct_dd_max_rays, deadline,
            balinski, tangent_dd_time, tangent_dd_time_sym, tangent_dd_max_rays, force_cone_fallback, cross_check, prog,
            slice_ctx,
        )
        if cached_orbits is not None:
            # cross-check mode: the reused list must equal the freshly computed one orbit by orbit
            fresh = {eng.canon_subgroup(inc_to_z(o[2], n_words_v), H_v, m_f)[0] for o in result[0]}
            reused = {eng.canon_subgroup(inc_to_z(o[2], n_words_v), H_v, m_f)[0] for o in cached_orbits}
            assert fresh == reused, f"Reused facet list has {len(reused)} orbits, fresh computation {len(fresh)}"
            ENGINE_STATS["face_cache_cross_checks"] += 1
        elif use_cache:
            face_cache_store(eng, slice_ctx, m_f, result[0])
        if shared_orbits is not None:
            # cross-check mode: the list from the shared cache equals the freshly computed one
            fresh = {eng.canon_subgroup(inc_to_z(o[2], n_words_v), H_v, m_f)[0] for o in result[0]}
            reused = {eng.canon_subgroup(inc_to_z(o[2], n_words_v), H_v, m_f)[0] for o in shared_orbits}
            assert fresh == reused, f"Shared cache gives {len(reused)} facet orbits, fresh computation {len(fresh)}"
            ENGINE_STATS["shared_cache_cross_checks"] += 1
        elif shared_face is not None:
            shared.store(slice_ctx, shared_face, result[0])
        return result
    except Exception:
        if not getattr(expand_face_ns_bypass, "_failure_stack", None):
            expand_face_ns_bypass._failure_stack = progress_snapshot()
        raise
    finally:
        PROGRESS_STACK.pop()
        if claimed:
            shared.release(shared_face[0])


def _expand_face_ns_bypass_body(
    eng, V_face, A_pos_face, b_pos_face, H_v, H_pos, depth, direct_dd_time, direct_dd_max_rays, deadline,
    balinski, tangent_dd_time, tangent_dd_time_sym, tangent_dd_max_rays, force_cone_fallback, cross_check, prog,
    slice_ctx=None,
):
    m_f, dim_f = V_face.shape
    n_sym = H_v.shape[0]
    M = len(A_pos_face)
    n_words_v = max(1, (m_f + 63) >> 6)
    n_words_pos = max(1, (M + 63) >> 6)
    t_ns0 = time.time()
    pad = "  " * depth
    nonzero_pos = np.array([any(int(x) != 0 for x in A_pos_face[i]) for i in range(M)], dtype=bool)
    pos_zero_nz = _exact_pos_zero_matrix(A_pos_face[nonzero_pos], b_pos_face[nonzero_pos], V_face)
    A_pos_is_i64 = A_pos_face.dtype == np.int64 and b_pos_face.dtype == np.int64
    A_pos_max_abs = _arr_max_abs_i64(A_pos_face) if (A_pos_is_i64 and M > 0) else 0
    b_pos_max_abs = _arr_max_abs_i64(b_pos_face) if (A_pos_is_i64 and M > 0) else 0

    def exact_slacks_i64_or_py(pn: tuple[int, ...], pd: int):
        max_pn = max((abs(x) for x in pn), default=0)
        if (
            A_pos_is_i64
            and abs(pd) < (1 << 58)
            and b_pos_max_abs * abs(pd) + dim_f * A_pos_max_abs * max_pn < (1 << 58)
        ):
            arr = b_pos_face * np.int64(pd) - A_pos_face @ np.array(pn, dtype=np.int64)
            return arr, None
        s_py = [
            int(b_pos_face[j]) * pd - sum(int(A_pos_face[j, col]) * pn[col] for col in range(dim_f))
            for j in range(M)
        ]
        return None, s_py

    def mask_of(pn: tuple[int, ...], pd: int) -> np.ndarray:
        ns_arr, ns_py = exact_slacks_i64_or_py(pn, pd)
        if ns_arr is not None:
            assert int(ns_arr[nonzero_pos].min()) == 0
            return ((ns_arr == 0) & nonzero_pos).astype(np.int8)
        assert min(ns_py[j] for j in range(M) if nonzero_pos[j]) == 0
        return np.array([1 if (nonzero_pos[j] and ns_py[j] == 0) else 0 for j in range(M)], dtype=np.int8)

    cent_num = V_face.sum(axis=0)
    cent_den = m_f
    cent_num_py = [int(x) for x in cent_num]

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
    n_cone_fallbacks = 0
    cone_fallback_sec = 0.0

    # Outer vertices by slicing the outer polytope of the parent (no tangent cone at a vertex of the face).
    sliced = None
    if slice_ctx is not None and slice_ctx.get("provider") is not None:
        sliced = slice_ctx["provider"]()
    if sliced is not None:
        prog["stage"] = "outer_vertices_sliced"
        if depth <= TRACE_DEPTH:
            info = sliced[2]
            print(
                f"{pad}[slice_d{depth}] |V|={m_f}, dim={dim_f}, |H|={n_sym}: {info['orbits']} outer vertex orbits from "
                f"{info['events']} slice vertices over {info['images']} images in {info['sec']:.1f}s",
                flush=True,
            )
        if not cross_check:
            ns_known = dict(sliced[0])
            ns_queue = []

    while ns_queue:
        if deadline is not None and time.time() > deadline:
            raise TimeoutError("Deadline exceeded during NS_face enumeration")
        key = ns_queue.pop(0)
        prog["outer_orbits_found"] = len(ns_known)
        prog["outer_orbits_expanded"] += 1
        p_num, p_den, z_mask, stab_w, _ = ns_known[key]
        act_idx = np.flatnonzero(z_mask)
        gens = -A_pos_face[act_idx]
        t_lim = tangent_dd_time_sym if stab_w >= 4 else tangent_dd_time
        cap_t = 40000 if stab_w >= 4 else tangent_dd_max_rays
        if deadline is not None:
            t_lim = min(t_lim, max(1.0, deadline - time.time()))
        if force_cone_fallback:
            st_t, rays_i64, big_rays, peak_t = -3, None, None, 0
        else:
            st_t, rays_i64, big_rays, peak_t = tangent_rays_escalating(eng, gens, cap_t, t_lim)
        # Stabiliser-invariant interior ray: direction from w to the barycentre of the face.
        d0 = [p_den * cent_num_py[j] - m_f * p_num[j] for j in range(dim_f)]

        def stabiliser_on_active_rows():
            keep_w = eng.filter_stabilizer(inc_to_z(z_mask, n_words_pos), H_pos, M)
            assert len(keep_w) == stab_w
            return restrict_inv_perms_u16(np.ascontiguousarray(H_pos[keep_w], dtype=np.uint16), act_idx)

        if st_t == 0:
            mult_i64 = [1] * len(rays_i64)
            big = [(r, 1) for r in big_rays]
            if cross_check and len(act_idx) > dim_f:
                cross_check_cone_against_dd(
                    eng, gens, d0, stabiliser_on_active_rows(), rays_i64, big_rays, deadline=deadline, balinski=balinski
                )
        else:
            # Cone fallback: rays modulo the stabiliser H_w of the vertex inside the face group.
            tc0 = time.time()
            H_act = stabiliser_on_active_rows()
            try:
                reps, cstats = cone_extreme_rays_mod_H(eng, gens, d0, H_act, deadline=deadline, balinski=balinski)
            except OverflowError as exc:
                raise RuntimeError(
                    f"NS_face tangent cone failed at depth={depth}: DD st={st_t}, m={len(act_idx)}, d={dim_f}, "
                    f"peak={peak_t}; cone fallback: {exc}"
                ) from exc
            rays_i64, mult_i64, big = _split_rays(reps, dim_f)
            n_cone_fallbacks += 1
            prog["cone_fallbacks"] = n_cone_fallbacks
            cone_fallback_sec += time.time() - tc0
            ENGINE_STATS["face_cone_fallbacks"] += 1
            if depth <= TRACE_DEPTH:
                print(
                    f"  {pad}[d{depth} cone fallback] denom={p_den}, act={len(act_idx)}, dim={dim_f}, |H_w|={stab_w} -> "
                    f"{len(reps)} ray orbits ({cstats['method']}, balinski_stop={cstats.get('balinski_stop', False)}) "
                    f"in {time.time() - tc0:.1f}s",
                    flush=True,
                )

        slacks_arr, slacks_py = exact_slacks_i64_or_py(p_num, p_den)
        fallback_rays: list[tuple[int, ...]] = [tuple(int(x) for x in r) for r, _ in big]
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
                nz_mask = mask_of(nnum, nden)
                ns = int(out_stabs[r_idx])
                n_loc = nden == 1 and nnum in local_set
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
            nz_mask = mask_of(nnum, nden)
            nk, ns = eng.canon_subgroup(inc_to_z(nz_mask, n_words_pos), H_pos, M)
            if nk not in ns_known:
                n_loc = nden == 1 and nnum in local_set
                ns_known[nk] = (nnum, nden, nz_mask, ns, n_loc)
                ns_queue.append(nk)

    if sliced is not None and cross_check:
        assert set(sliced[0]) == set(ns_known), (
            f"Slicing found {len(sliced[0])} outer vertex orbits, the edge walk {len(ns_known)}"
        )
        for key_s, rec_s in sliced[0].items():
            assert rec_s[3] == ns_known[key_s][3] and rec_s[4] == ns_known[key_s][4]
        ENGINE_STATS["slice_cross_checks"] += 1
        ENGINE_STATS["slice_cross_check_orbits"] += len(ns_known)

    # Slicer for the facets of this face, built on first use from its outer vertices.
    slicer_box: list = []

    def my_slicer():
        if not slicer_box:
            tm = slice_ctx["tm"]
            chain = slice_ctx["chain"]
            keep = slice_ctx["keep"]
            recs = list(ns_known.values())
            P_red = np.array([r[0] for r in recs], dtype=np.int64).reshape(len(recs), dim_f)
            dens_red = np.array([r[1] for r in recs], dtype=np.int64)
            P_full, dens_full = lift_points(chain, P_red, dens_red)
            rep_tables, rep_dens = tm.tables_of_cg(P_full, dens_full)
            rep_local = np.array([bool(r[4]) for r in recs], dtype=bool)
            V_full, V_den = lift_points(chain, V_face, np.ones(m_f, dtype=np.int64))
            vertex_tables, v_dens = tm.tables_of_cg(V_full, V_den)
            assert int(v_dens.max()) == 1

            def edges_of(idx_e: int):
                r = recs[idx_e]
                nums, dns = edge_endpoints(
                    eng, A_pos_face, b_pos_face, nonzero_pos, r[0], r[1], r[2], H_pos, r[3], deadline=deadline,
                    center=(cent_num_py, cent_den),
                )
                e_full, e_den = lift_points(chain, nums, dns)
                return tm.tables_of_cg(e_full, e_den)

            def edge_source():
                return LazyEdges(edges_of)

            slicer_box.append(
                OuterSlicer(eng, tm, chain, keep, rep_tables, rep_dens, rep_local, edge_source, vertex_tables, H_pos, H_v)
            )
        return slicer_box[0]

    if slice_ctx is not None and depth == 1 and slice_ctx.get("top") is None:
        sl_top = my_slicer()
        slice_ctx["top"] = {
            "H_v": H_v.astype(np.int64),
            "H_v_u16": np.ascontiguousarray(H_v, dtype=np.uint16),
            "pistar": sl_top._explicit_group(),
            "vertex_tables": sl_top.vertex_tables,
            "cache": {},
        }
        slice_ctx["top_idx"] = np.arange(m_f, dtype=np.int64)

    nonlocal_ns = [v for v in ns_known.values() if not v[4]]
    tot_ns_verts = sum(n_sym // v[3] for v in ns_known.values())
    tot_ns_loc = sum(n_sym // v[3] for v in ns_known.values() if v[4])
    assert tot_ns_loc == m_f, f"NS_face local count mismatch: {tot_ns_loc} vs {m_f}"
    prog["stage"] = "ridges"
    prog["outer_orbits_found"] = len(ns_known)
    if depth <= TRACE_DEPTH:
        print(
            f"{pad}[ns_bypass_d{depth}] |V|={m_f}, dim={dim_f}, |H|={n_sym}: NS_face complete in {time.time() - t_ns0:.1f}s "
            f"({len(ns_known)} orbits, {len(nonlocal_ns)} nonlocal, {tot_ns_verts:,} verts, "
            f"cone_fallbacks={n_cone_fallbacks} in {cone_fallback_sec:.1f}s)",
            flush=True,
        )

    cent_f = cent_num / cent_den
    U_f = V_face.astype(np.float64) - cent_f
    b_ub_f = np.ones(m_f, dtype=np.float64)
    bounds_f = [(None, None)] * dim_f
    rng = np.random.default_rng(777 + depth * 997 + m_f)

    known_nonpos = {}
    queue_r: list = []  # heap of (incidence count, insertion index, key)
    # Progress of a class is saved while its ridges are expanded: the known ridge orbits and which of them
    # are done.  A ridge is marked done only after all its neighbours are registered, so a saved state can
    # be continued by another process without expanding the done ridges again.
    progress_path = slice_ctx.get("progress_path") if (slice_ctx is not None and depth == 1) else None
    done_keys: set = set()
    progress = {"saved": time.time(), "stats0": Counter(ENGINE_STATS), "elapsed0": 0.0, "resumed": False, "fresh": 0}
    save_every = float(os.environ.get("OQP1_3342_PROGRESS_SEC", "60"))
    stop_after = int(os.environ.get("OQP1_3342_STOP_AFTER_RIDGES", "0"))

    def save_progress(force: bool = False) -> None:
        if progress_path is None:
            return
        progress["fresh"] += 0 if force else 1
        # A run can be asked to stop between two ridges: by the file `stop_requested` next to the
        # checkpoints, or after a fixed number of ridges (used by the tests).
        stop = (stop_after and progress["fresh"] >= stop_after) or progress_path.with_name("stop_requested").exists()
        if not (force or stop or time.time() - progress["saved"] >= save_every):
            return
        keys = list(known_nonpos)
        delta = Counter(ENGINE_STATS)
        delta.subtract(progress["stats0"])
        tmp = progress_path.with_name(progress_path.stem + ".tmp.npz")
        np.savez(
            tmp,
            rc=np.array([[int(x) for x in known_nonpos[k][0]] for k in keys], dtype=np.int64).reshape(len(keys), dim_f),
            rb=np.array([int(known_nonpos[k][1]) for k in keys], dtype=np.int64),
            inc=np.array([known_nonpos[k][2] for k in keys], dtype=np.uint8).reshape(len(keys), m_f),
            done=np.array([k in done_keys for k in keys], dtype=bool),
            counters=np.array(json.dumps({k: int(v) for k, v in delta.items() if v})),
            elapsed=np.array(progress["elapsed0"] + time.time() - t_ns0),
            depth_used=np.array(sub_depth_used),
        )
        os.replace(tmp, progress_path)
        progress["saved"] = time.time()
        if stop and not force:
            raise TimeoutError("Stop requested between two ridges; the state of the class is saved")

    def register_face_facet(rc: tuple[int, ...], rb: int, inc_f: np.ndarray):
        sat_i = np.flatnonzero(inc_f)
        if bool(np.any(np.all(pos_zero_nz[:, sat_i], axis=1))):
            return False, True
        rk, rs = eng.canon_subgroup(inc_to_z(inc_f, n_words_v), H_v, m_f)
        if rk not in known_nonpos:
            known_nonpos[rk] = (rc, rb, inc_f, rs)
            heapq.heappush(queue_r, (int(len(sat_i)), len(known_nonpos), rk))
            return True, False
        return False, False

    max_r_verts = 0
    sub_depth_used = depth
    V_face_list = V_face.tolist()
    n_r_done = 0

    busy_r: list = []  # ridges that another process is expanding; they are taken up again at the end
    waited_r: set = set()

    def drain_queue_r():
        nonlocal max_r_verts, sub_depth_used, n_r_done
        while queue_r or busy_r:
            if deadline is not None and time.time() > deadline:
                raise TimeoutError("Deadline exceeded during ridge queue expansion")
            if not queue_r:
                for item in busy_r:
                    waited_r.add(item[2])
                    heapq.heappush(queue_r, item)
                busy_r.clear()
            q_item = heapq.heappop(queue_r)
            rk = q_item[2]
            rc, rb, inc_f, rs = known_nonpos[rk]
            r_sat_idx = np.flatnonzero(inc_f)
            if len(r_sat_idx) > max_r_verts:
                max_r_verts = len(r_sat_idx)
            if rk in done_keys and progress["resumed"]:
                n_r_done += 1  # expanded by an earlier process of this class; its neighbours are all registered
                continue
            prog["ridge_orbits_known"] = len(known_nonpos)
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

            child_global = None
            if slice_ctx is not None and slice_ctx.get("global_idx") is not None:
                child_global = slice_ctx["global_idx"][r_sat_idx]

            # (e) When a facet of the polytope with a complete ridge list contains this ridge, the facets
            # of the ridge are read off from that list.
            via = None
            search = slice_ctx.get("flag_search") if slice_ctx is not None else None
            ridge_flag = None
            if search is not None and child_global is not None:
                tm_c = slice_ctx["tm"]
                c_full = [0] * tm_c.D
                for pos, col in enumerate(slice_ctx["keep"]):
                    c_full[int(col)] = int(rc[pos])
                ridge_flag = slice_ctx["flag"] + [tm_c.slack_weights(c_full, rb)]
                cont = search(ridge_flag)
                if cont is not None:
                    via = facets_inside_container(cont, child_global, dim_f - 1)
            if via is not None and not cross_check:
                n_words_r = max(1, (len(r_sat_idx) + 63) >> 6)
                chain_r = slice_ctx["chain"] + [(tuple(int(x) for x in rc), int(rb), int(rj_drop))]
                VT_r = slice_ctx["VT"][child_global]
                seen_g: set = set()
                for om_g, inc_g in zip(*via):
                    gk, _ = eng.canon_subgroup(inc_to_z(inc_g.astype(np.int8), n_words_r), H_r_v, len(r_sat_idx))
                    if gk in seen_g:
                        continue
                    seen_g.add(gk)
                    slack = VT_r @ om_g
                    assert int(slack.min()) >= 0 and np.array_equal(slack == 0, inc_g.astype(bool)), (
                        "A facet taken from the container is not cut out by the carried inequality"
                    )
                    s_rc, s_rb = _ineq_in_face_coords(slice_ctx["tm"], chain_r, om_g)
                    nrc, nrb, ninc = rotate_ridge_exact(V_face, V_face_list, rc, rb, inc_f, s_rc, s_rb, rj_drop)
                    register_face_facet(nrc, nrb, ninc)
                ENGINE_STATS["container_faces"] += 1
                ENGINE_STATS["container_facets"] += int(len(via[0]))
                done_keys.add(rk)
                save_progress()
                n_r_done += 1
                prog["ridge_orbits_known"] = len(known_nonpos)
                prog["ridge_orbits_expanded"] = n_r_done
                dt_r = time.time() - tr0
                if depth <= TRACE_DEPTH and (dt_r >= 5.0 or n_r_done % 100 == 0):
                    print(
                        f"  {pad}[d{depth} ridge #{n_r_done}] |V_r|={len(r_sat_idx)}, |H_r|={rs}, "
                        f"method=container_d{depth + 1} ({len(via[0])} facets), dt={dt_r:.1f}s, "
                        f"nonpos={len(known_nonpos)}, q_r={len(queue_r)}",
                        flush=True,
                    )
                continue

            # Large ridges are expanded modulo their full stabiliser in the relabelling group, which
            # contains the stabiliser inside the group of this face and is often much larger.
            full_group = None
            if child_global is not None:
                if SLICING["full_stabilisers"] and len(r_sat_idx) >= SLICING["cache_min_vertices"]:
                    K_v, K_pos = full_stabiliser_of_face(eng, slice_ctx["tm"], child_global)
                    assert K_v.shape[0] % rs == 0, "The stabiliser in the face group must divide the full stabiliser"
                    full_group = (K_v, K_pos)
                    H_r_v, H_r_pos = K_v, K_pos
                    ENGINE_STATS["full_stabiliser_faces"] += 1
                    ENGINE_STATS["full_stabiliser_index_sum"] += K_v.shape[0] // rs

            child_ctx = None
            if slice_ctx is not None:

                def child_provider(
                    rc=rc, rb=rb, inc_f=inc_f, rj_drop=rj_drop, V_r=V_r, A_pos_r=A_pos_r, H_r_pos=H_r_pos, rs=rs
                ):
                    return my_slicer().child_vertices(
                        rc, rb, inc_f, rj_drop, V_r, A_pos_r, H_r_pos, expected_images=n_sym // rs
                    )

                child_ctx = {
                    "tm": slice_ctx["tm"],
                    "chain": slice_ctx["chain"] + [(tuple(int(x) for x in rc), int(rb), int(rj_drop))],
                    "keep": np.array([col for pos, col in enumerate(slice_ctx["keep"]) if pos != rj_drop], dtype=np.int64),
                    "provider": child_provider,
                    "top": slice_ctx.get("top"),
                    "top_idx": slice_ctx["top_idx"][r_sat_idx] if slice_ctx.get("top") is not None else None,
                    "global_idx": child_global,
                    "VT": slice_ctx.get("VT"),
                    "flag": ridge_flag,
                    "flag_search": search,
                    "shared_cache": slice_ctx.get("shared_cache"),
                    "shared_nowait": depth == 1 and rk not in waited_r,
                }

            try:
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
                    balinski=balinski,
                    tangent_dd_time=tangent_dd_time,
                    tangent_dd_time_sym=tangent_dd_time_sym,
                    tangent_dd_max_rays=tangent_dd_max_rays,
                    force_cone_fallback=force_cone_fallback,
                    cross_check=cross_check,
                    slice_ctx=child_ctx,
                )
            except FaceBusy:
                busy_r.append(q_item)  # the other ridges first; this one is waited for at the end
                ENGINE_STATS["shared_cache_deferred"] += 1
                continue
            sub_depth_used = max(sub_depth_used, int(sub_stats.get("max_depth", depth + 1)))
            if via is not None:
                # cross-check mode: the list read off from the container equals the computed one
                n_words_r = max(1, (len(r_sat_idx) + 63) >> 6)
                k_std = {eng.canon_subgroup(inc_to_z(o[2], n_words_r), H_r_v, len(r_sat_idx))[0] for o in sub_orbits}
                k_via = {
                    eng.canon_subgroup(inc_to_z(g.astype(np.int8), n_words_r), H_r_v, len(r_sat_idx))[0] for g in via[1]
                }
                assert k_std == k_via, (
                    f"Container rule gives {len(k_via)} facet orbits of a face, the direct computation {len(k_std)}"
                )
                ENGINE_STATS["container_cross_checks"] += 1
                ENGINE_STATS["container_cross_check_facets"] += int(len(via[0]))
            if full_group is not None and full_group[0].shape[0] > rs:
                # The list is complete modulo the full stabiliser; every image is a facet of the ridge and is
                # rotated here (the stabiliser inside this face group is a subgroup, so nothing is missed).
                r_tables, r_dens = slice_ctx["tm"].tables_of_cg(
                    *lift_points(child_ctx["chain"], V_r, np.ones(len(r_sat_idx), dtype=np.int64))
                )
                assert int(r_dens.max()) == 1
                star = orient_group_tables(r_tables, full_group[1], full_group[0])
                for s_rc, s_rb, s_inc, _ in sub_orbits:
                    for i_rc, i_rb, _ in images_under_group(
                        slice_ctx["tm"], child_ctx["chain"], child_ctx["keep"], r_tables, star, full_group[0],
                        s_rc, s_rb, s_inc,
                    ):
                        nrc, nrb, ninc = rotate_ridge_exact(V_face, V_face_list, rc, rb, inc_f, i_rc, i_rb, rj_drop)
                        register_face_facet(nrc, nrb, ninc)
            else:
                for s_rc, s_rb, _, _ in sub_orbits:
                    nrc, nrb, ninc = rotate_ridge_exact(V_face, V_face_list, rc, rb, inc_f, s_rc, s_rb, rj_drop)
                    register_face_facet(nrc, nrb, ninc)
            done_keys.add(rk)
            save_progress()
            n_r_done += 1
            prog["ridge_orbits_known"] = len(known_nonpos)
            prog["ridge_orbits_expanded"] = n_r_done
            dt_r = time.time() - tr0
            if depth <= TRACE_DEPTH and (dt_r >= 5.0 or n_r_done % 100 == 0):
                print(
                    f"  {pad}[d{depth} ridge #{n_r_done}] |V_r|={len(r_sat_idx)}, |H_r|={rs}, "
                    f"method={sub_stats.get('method')}, dt={dt_r:.1f}s, nonpos={len(known_nonpos)}, q_r={len(queue_r)}",
                    flush=True,
                )

    # Exact barycentric certificate that an image h(f) of a known facet f is violated by p:
    # B_inv_den * (rc_h . p_num - rb_h * p_den) == - sum_k w_num[k] * s_f[h[basis_idx[k]]]
    basis_idx, B_inv_num, _ = _exact_barycentric_inv(V_face)
    d1 = dim_f + 1
    H_basis = np.ascontiguousarray(H_v[:, basis_idx], dtype=np.int64)
    B_inv_f = np.array(B_inv_num, dtype=np.float64)
    uncert_indices = list(range(len(nonlocal_ns)))
    W_num_cache: list[list[int] | None] = [None] * len(nonlocal_ns)
    if nonlocal_ns:
        P_ext_f = np.empty((len(nonlocal_ns), d1), dtype=np.float64)
        for idx, (pn, pd, _, _, _) in enumerate(nonlocal_ns):
            for j in range(dim_f):
                P_ext_f[idx, j] = float(pn[j])
            P_ext_f[idx, dim_f] = -float(pd)
        W_all_f = P_ext_f @ B_inv_f
    else:
        W_all_f = np.empty((0, d1), dtype=np.float64)

    # Exact integer weights for all vertices at once when 64 bits are enough.
    W_num_all = None
    if nonlocal_ns:
        max_binv = max(abs(x) for row_b in B_inv_num for x in row_b)
        max_pext = max(max(max(abs(x) for x in rec_n[0]), rec_n[1]) for rec_n in nonlocal_ns)
        if d1 * max_binv * max_pext < _I62:
            P_ext_i = np.array([list(rec_n[0]) + [-rec_n[1]] for rec_n in nonlocal_ns], dtype=np.int64)
            W_num_all = P_ext_i @ np.array(B_inv_num, dtype=np.int64)

    def get_w_num(idx: int) -> list[int]:
        w = W_num_cache[idx]
        if w is None:
            if W_num_all is not None:
                w = W_num_all[idx].tolist()
            else:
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
            S_h_f = s_f_f[H_basis]
            W_sub = W_all_f[uncert_indices]
            dots = W_sub @ S_h_f.T
            min_vals = dots.min(axis=1)
            min_h = dots.argmin(axis=1)
            still_uncert: list[int] = []
            for local_i, orig_idx in enumerate(uncert_indices):
                if min_vals[local_i] < -1e-6:
                    hb = int(min_h[local_i])
                    wn = get_w_num(orig_idx)
                    exact_dot = sum(wn[k] * s_f_py[int(H_basis[hb, k])] for k in range(d1))
                    if exact_dot < 0:
                        continue  # exact integer proof that the image of f under h is violated by p
                still_uncert.append(orig_idx)
            uncert_indices = still_uncert

    if progress_path is not None and progress_path.exists():
        with np.load(progress_path) as z:
            for rc_s, rb_s, inc_s, done_s in zip(z["rc"], z["rb"], z["inc"], z["done"]):
                _, was_pos = register_face_facet(tuple(int(x) for x in rc_s), int(rb_s), inc_s.astype(np.int8))
                assert not was_pos
                if bool(done_s):
                    done_keys.add(eng.canon_subgroup(inc_to_z(inc_s.astype(np.int8), n_words_v), H_v, m_f)[0])
            ENGINE_STATS.update(json.loads(str(z["counters"])))
            progress["elapsed0"] = float(z["elapsed"])
            sub_depth_used = max(sub_depth_used, int(z["depth_used"]))
        progress["resumed"] = True
        if depth <= TRACE_DEPTH:
            print(
                f"{pad}[ns_bypass_d{depth}] continuing a saved state: {len(known_nonpos)} ridge orbits known, "
                f"{len(done_keys)} done, {progress['elapsed0']:.0f}s spent before",
                flush=True,
            )
        drain_queue_r()
        filter_certified_by_known()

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
        drain_queue_r()
        filter_certified_by_known()

    if depth <= TRACE_DEPTH:
        print(
            f"{pad}[ns_bypass_d{depth}] |V|={m_f}, |H|={n_sym} DONE in {time.time() - t_ns0:.1f}s: lp_seeds={n_lp_seeds}, "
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
        "ns_face_cone_fallbacks": int(n_cone_fallbacks),
        "outer_vertices_by": "slicing" if (sliced is not None and not cross_check) else "edge_walk",
        "nonpos_orbits": int(len(known_nonpos)),
        "pos_orbits": int(len(pos_orbits)),
        "nonpos_facets_total": int(tot_nonpos),
        "max_ridge_verts": int(max_r_verts),
        "sec_before_restart_int": int(round(progress["elapsed0"])),
    }


# ---------------------------------------------------------------------------------------------
# Scenario driver
# ---------------------------------------------------------------------------------------------


def lift_inequality(small: tuple[int, int, int, int], big: tuple[int, int, int, int], c_small) -> list[int]:
    """Embed an inequality of the scenario `small` into the scenario `big` (componentwise >=).

    In Collins-Gisin coordinates the lifting that ignores the extra settings and merges the extra
    outcomes with the last outcome keeps every coefficient and sets the new coordinates to zero.
    """
    Xs, Ys, As, Bs = small
    X, Y, A, B = big
    assert Xs <= X and Ys <= Y and As <= A and Bs <= B
    out = [0] * (X * (A - 1) + Y * (B - 1) + X * Y * (A - 1) * (B - 1))
    off_b = X * (A - 1)
    off_ab = off_b + Y * (B - 1)
    ptr = 0
    for x in range(Xs):
        for a in range(As - 1):
            out[x * (A - 1) + a] = int(c_small[ptr])
            ptr += 1
    for y in range(Ys):
        for b in range(Bs - 1):
            out[off_b + y * (B - 1) + b] = int(c_small[ptr])
            ptr += 1
    for x in range(Xs):
        for y in range(Ys):
            for a in range(As - 1):
                for b in range(Bs - 1):
                    out[off_ab + ((x * Y + y) * (A - 1) + a) * (B - 1) + b] = int(c_small[ptr])
                    ptr += 1
    assert ptr == len(c_small)
    return out


def certified_facet_incidence(V: np.ndarray, c: list[int], b: int) -> np.ndarray | None:
    """Incidence vector of c . v <= b if it is exactly a facet of conv(V), else None."""
    D = V.shape[1]
    vals = [sum(int(V[i, j]) * c[j] for j in range(D)) for i in range(V.shape[0])]
    if max(vals) != b or min(vals) == b:
        return None
    sat = [i for i, v in enumerate(vals) if v == b]
    if len(sat) < D:
        return None
    diffs = V[sat[1:]] - V[sat[0]]
    if rank_mod_p(diffs) != D - 1 and exact_rank_q(diffs.tolist()) != D - 1:
        return None
    inc = np.zeros(V.shape[0], dtype=np.int8)
    inc[sat] = 1
    return inc


def class_key_id(key) -> str:
    """Short stable identifier of a class (hash of its canonical form), used in adjacency records."""
    return hashlib.sha256(repr(tuple(key)).encode()).hexdigest()[:20]


def _save_checkpoint(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload))
    os.replace(tmp, path)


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
    balinski: bool = True,
    order: str = "asc",
    checkpoint: Path | None = None,
    progress_marks: tuple[float, ...] = (),
    force_cone_fallback: bool = False,
    force_bypass: bool = False,
    cross_check: bool = False,
    random_seeds: int = 0,
    seed_certificates: tuple[Path, ...] = (),
    worker: tuple[int, int] | None = None,
    merge_workers: int = 0,
    direct_dd_time: float | None = None,
    direct_dd_cap: int | None = None,
    dd_only: bool = False,
    assign: tuple[int, ...] | None = None,
    merge_only: bool = False,
    refresh_adjacency: bool = False,
    finalize_partial: bool = False,
    leave_unexpanded: tuple[tuple[int, int], ...] = (),
) -> dict:
    """Prove the facet list of L(X,Y,A,B) complete.

    `direct_dd_time` / `direct_dd_cap` give every class a direct double description of its
    ridges with that time limit and ray cap before the bypass is used; with `dd_only` a class
    whose double description does not finish is left unexpanded instead (the run then stops
    incomplete and can be resumed with other settings).

    With `worker=(k, n)` the process only expands the classes assigned to worker k of n (the
    unexpanded classes of the shared checkpoint except those of `leave_unexpanded`, in a fixed
    order, dealt round-robin) and saves its own checkpoint; `merge_workers=n` loads those worker
    checkpoints before continuing.
    """
    t0 = time.time()
    ENGINE_STATS.clear()
    PROGRESS_STACK.clear()
    expand_face_ns_bypass._failure_stack = None
    deadline = (t0 + time_limit) if time_limit is not None else None
    V_list, _, D = build_scenario(X, Y, A, B)
    V = np.array(V_list, dtype=np.int64)
    N = len(V)
    g_ord = group_order(X, Y, A, B)
    A_pos_l, b_pos_l, _ = build_positivity_ineqs(X, Y, A, B)
    A_pos = np.array(A_pos_l, dtype=np.int64)
    b_pos = np.array(b_pos_l, dtype=np.int64)
    tag = f"({X},{Y},{A},{B})"

    print(f"[{tag}] Starting: D={D}, |V|={N}, M={len(A_pos)}, |G|={g_ord:,}", flush=True)

    resume = None
    if checkpoint is not None and checkpoint.exists():
        resume = json.loads(checkpoint.read_text())
        assert resume["scenario"] == [X, Y, A, B]
        print(
            f"[{tag}] Resuming from checkpoint: {len(resume['classes'])} classes, "
            f"{sum(1 for c in resume['classes'] if c['expanded'])} expanded, prior wall {resume['wall_sec_int']}s",
            flush=True,
        )

    # 1. Exact NS extreme vertex classification
    if resume is not None:
        ns_orbits = resume["ns_orbits"]
        ns_diag = resume["ns_diag"]
        prior_wall = int(resume["wall_sec_int"])
    else:
        prior_wall = 0
        ns_orbits, ns_diag = prove_ns_vertices_complete(
            eng, X, Y, A, B, deadline=deadline, balinski=balinski, cross_check=cross_check
        )
    if ns_orbits is None:
        print(f"[{tag}] NS incomplete: {ns_diag}", flush=True)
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
        f"[{tag}] NS complete in {ns_diag['elapsed_sec_int']}s: "
        f"{len(ns_orbits)} orbits, {tot_ns_verts:,} vertices",
        flush=True,
    )
    ns_engine = {k: int(v) for k, v in sorted(ENGINE_STATS.items())}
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
            "ns_engine_counters": ns_engine,
            "diagnostic": ns_diag,
        }

    # 2. Positivity (bypassed at depth 0) + one violated facet for every nonlocal NS orbit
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
            if assignment is None:
                queue.append(key)  # a worker leaves classes it discovers to the merge run
            return True, key
        return False, key

    proof_info = {}
    class_sec = {}
    ns_witnesses = []
    seed_sources = [json.loads(Path(sp).read_text())["scenario"] for sp in seed_certificates]
    if resume is not None and not seed_sources:
        seed_sources = resume.get("seed_sources", [])
    # Counters of earlier processes of the same proof (checkpoint lineage and merged workers).
    earlier_counters: Counter = Counter(resume.get("engine_counters", {}) if resume is not None else {})
    assignment = None
    worker_ck = None
    worker_prior = 0
    worker_counters: Counter = Counter()  # of earlier processes of the same worker
    refresh_set: set = set()

    def absorb(src: dict) -> None:
        for crec in src["classes"]:
            c_t = tuple(int(x) for x in crec["c"])
            b_i = int(crec["b"])
            inc = (V @ np.array(c_t, dtype=np.int64) == b_i).astype(np.int8)
            _, key = add(c_t, b_i, inc)
            if crec["expanded"] and key != pos_key and key not in expanded:
                expanded.add(key)
                proof_info[key] = crec["proof_info"]
                class_sec[key] = int(crec.get("sec_int", 0))

    if worker is not None or merge_workers:
        assert resume is not None and checkpoint is not None, "Worker and merge modes need the shared checkpoint"
    if resume is not None:
        ns_witnesses = resume["ns_violation_witnesses"]
        absorb(resume)
        if worker is not None:
            k_w, n_w = worker
            pending_main = sorted(
                (k for k in known if k not in expanded and (known[k][2], known[k][3]) not in leave_unexpanded),
                key=lambda kk: (known[kk][2], kk),
            )
            if assign is not None:
                assert len(assign) == len(pending_main), f"--assign needs {len(pending_main)} entries"
                assignment = {k: int(assign[i]) for i, k in enumerate(pending_main)}
            else:
                assignment = {k: i % n_w for i, k in enumerate(pending_main)}
            worker_ck = checkpoint.with_name(f"{checkpoint.stem}_w{k_w}of{n_w}.json")
            if worker_ck.exists():
                own = json.loads(worker_ck.read_text())
                absorb(own)
                worker_prior = int(own.get("worker_wall_sec_int", 0))
                worker_counters = Counter(own.get("engine_counters", {}))
        for k_m in range(merge_workers):
            part = checkpoint.with_name(f"{checkpoint.stem}_w{k_m}of{merge_workers}.json")
            if not part.exists():
                print(f"[{tag}] No checkpoint of worker {k_m}/{merge_workers}; its classes stay pending", flush=True)
                continue
            part_rec = json.loads(part.read_text())
            absorb(part_rec)
            prior_wall += int(part_rec.get("worker_wall_sec_int", 0))
            earlier_counters.update(part_rec.get("engine_counters", {}))
        if refresh_adjacency:
            # Classes expanded before ridge counts were recorded are expanded once more.
            for k in list(expanded):
                if k != pos_key and "adjacent" not in proof_info.get(k, {}):
                    expanded.discard(k)
                    proof_info.pop(k, None)
                    refresh_set.add(k)
        queue[:] = [
            k
            for k in known
            if k not in expanded and (assignment is None or assignment.get(k) == worker[0])
        ]
        if worker is not None:
            print(f"[{tag}] Worker {worker[0]}/{worker[1]}: {len(queue)} classes assigned", flush=True)
    else:
        cent_num = V.sum(axis=0)
        cent_den = N
        cent_f = cent_num / cent_den
        U = V.astype(np.float64) - cent_f
        b_ub = np.ones(N, dtype=np.float64)
        bounds = [(None, None)] * D
        rng = np.random.default_rng(12345)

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
            add(*cert)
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

        # Optional extra seeds: exactly certified facets proposed by random linear objectives.
        # Any certified facet may be added to the known set; such seeds are typically
        # low-incidence classes, which are expanded first in ascending order.
        n_extra = 0
        for _ in range(random_seeds):
            obj = rng.normal(size=D)
            res = linprog(-obj, A_ub=U, b_ub=b_ub, bounds=bounds, method="highs-ds")
            if res.success:
                cand = certify_facet_from_approx(V, res.x, cent_num, cent_den)
                if cand is not None:
                    is_new, _ = add(*cand)
                    n_extra += int(is_new)
        if random_seeds:
            print(f"[{tag}] {n_extra} additional classes from {random_seeds} random objectives", flush=True)

        # Optional extra seeds: liftings of the classes of smaller scenarios, each re-certified
        # exactly as a facet of this scenario before it is added.
        for cert_path in seed_certificates:
            src = json.loads(Path(cert_path).read_text())
            small = tuple(int(x) for x in src["scenario"])
            n_lift = 0
            for cls in src["classes"]:
                c_l = lift_inequality(small, (X, Y, A, B), cls["c"])
                g = abs(int(cls["b"]))
                for x in c_l:
                    g = math.gcd(g, abs(x))
                assert g == 1
                inc_l = certified_facet_incidence(V, c_l, int(cls["b"]))
                assert inc_l is not None, f"Lifted class {cls['id']} of {small} is not a facet of {tag}"
                is_new, _ = add(tuple(c_l), int(cls["b"]), inc_l)
                n_lift += int(is_new)
            print(f"[{tag}] {n_lift} additional classes lifted from {small}", flush=True)

    print(
        f"[{tag}] Seeded {len(known)} classes from {len(ns_witnesses)} nonlocal NS orbits "
        f"(t={time.time() - t0:.1f}s)",
        flush=True,
    )

    # (e) Ridge lists of expanded representatives, kept for the container rule.
    use_containers = bool(SLICING["containers"])
    tm_top = get_table_maps(X, Y, A, B)
    VT_glob = None
    ridge_store = None
    shared_cache = None
    transport_box: list = []
    if use_containers:
        assert SLICING["enabled"], "The container rule is used inside the bypass with slicing (--slice)"
        VT_glob, vt_den = tm_top.tables_of_cg(V, np.ones(N, dtype=np.int64))
        assert int(vt_den.max()) == 1
        ridge_store = RidgeStore(checkpoint.with_name(f"{checkpoint.stem}_ridges") if checkpoint is not None else None)
        shared_cache = SharedFaceCache(
            eng, tm_top, VT_glob, checkpoint.with_name(f"{checkpoint.stem}_faces") if checkpoint is not None else None
        )

    def record_ridges(key_r, inc_r, sat_r, cols_r, rc_list, rb_list) -> None:
        """Store all ridges of an expanded representative: vertex sets and table weights."""
        n_r = len(rc_list)
        C = np.zeros((n_r, D), dtype=np.int64)
        C[:, cols_r] = np.array([[int(x) for x in rc_i] for rc_i in rc_list], dtype=np.int64)
        rbv = np.array([int(x) for x in rb_list], dtype=np.int64)
        assert max(_arr_max_abs_i64(C), _arr_max_abs_i64(rbv)) < (1 << 24)
        slacks = rbv[:, None] - C @ V[sat_r].T
        assert int(slacks.min()) >= 0
        masks = np.zeros((n_r, N), dtype=np.uint8)
        masks[:, sat_r] = slacks == 0
        weights = rbv[:, None] * tm_top.nvec[None, :] - C @ tm_top.S
        assert np.array_equal(weights @ VT_glob[sat_r].T, slacks)
        assert len(np.unique(np.packbits(masks, axis=1), axis=0)) == n_r, "A ridge is listed twice"
        ridge_store.put(class_key_id(key_r), inc_r, masks, weights)

    def stored_ridges(nkey):
        ent = ridge_store.get(class_key_id(nkey))
        if ent is None and proof_info.get(nkey, {}).get("method") == "direct_dd_d1":
            # expanded by double description in a process that kept no ridge list: enumerate again
            c_n, b_n, _, _, _, inc_n = known[nkey]
            sat_n = np.flatnonzero(inc_n)
            jd = next((j for j in range(D) if abs(c_n[j]) == 1), None)
            if jd is None:
                jd = next(j for j in range(D) if c_n[j] != 0)
            cols_n = [col for col in range(D) if col != jd]
            st_n, rcs_n, rbs_n, _, _ = dd_facets_escalating(eng, V[sat_n][:, cols_n], 2_000_000, 3600.0)
            assert st_n == 0 and len(rcs_n) == proof_info[nkey]["n_ridges"]
            record_ridges(nkey, inc_n, sat_n, cols_n, rcs_n, rbs_n)
            ent = ridge_store.get(class_key_id(nkey))
        return ent

    def container_of_facet(ninc):
        """Ridge list of a facet of the polytope, carried over from its class representative (or None)."""
        nkey, _, _ = eng.canon_facet(ninc, X, Y, A, B)
        if nkey not in known:
            return None  # a facet of a new class; it is added when the ridges of the current class are rotated
        ent = stored_ridges(nkey)
        if ent is None:
            return None
        rep_inc, masks, omegas = ent
        if not transport_box:
            transport_box.append(RelabellingTransport(tm_top, VT_glob))
        gv, gt = transport_box[0].find(rep_inc, ninc)
        masks_t = np.empty_like(masks)
        masks_t[:, gv] = masks
        return masks_t, omegas, gt

    def _pick_drop(coeffs) -> int:
        j = next((k for k in range(len(coeffs)) if abs(coeffs[k]) == 1), None)
        return j if j is not None else next(k for k in range(len(coeffs)) if coeffs[k] != 0)

    def flag_levels(flag: list) -> list:
        """Vertex sets of the faces of a flag: flag[0] cuts a facet out of the polytope, flag[l] cuts
        the next face out of the face before it (table weights, valid on that face)."""
        cur = np.ones(N, dtype=bool)
        out = []
        for om in flag:
            cur = cur & ((VT_glob @ om) == 0)
            out.append(cur)
        return out

    def flag_rotate(flag: list, masks: list, i: int) -> list:
        """The flag with its face of level i replaced by the only other face that lies between the
        faces of levels i - 1 and i + 1 (exact rotation inside the face of level i - 1)."""
        chain: list = []
        keep = list(range(D))
        for lev in range(i):
            c_l, b_l = _ineq_in_face_coords(tm_top, chain, flag[lev])
            j_l = _pick_drop(c_l)
            chain.append((c_l, int(b_l), j_l))
            keep.pop(j_l)
        idx = np.flatnonzero(masks[i - 1]) if i > 0 else np.arange(N)
        V_amb = V[idx][:, keep]
        c_b, b_b = _ineq_in_face_coords(tm_top, chain, flag[i])
        inc_b = masks[i][idx].astype(np.int8)
        sl = int(b_b) - V_amb @ np.array(c_b, dtype=np.int64)
        assert int(sl.min()) >= 0 and np.array_equal(sl == 0, inc_b.astype(bool)), "Broken flag of faces"
        j_b = _pick_drop(c_b)
        c_a, b_a = _ineq_in_face_coords(tm_top, chain + [(c_b, int(b_b), j_b)], flag[i + 1])
        o_c, o_b, _ = rotate_ridge_exact(V_amb, V_amb.tolist(), c_b, b_b, inc_b, c_a, b_a, j_b)
        c_full = [0] * D
        for pos, col in enumerate(keep):
            c_full[col] = int(o_c[pos])
        # The old face of level i now cuts the face of level i + 1 out of the new one.
        return flag[:i] + [tm_top.slack_weights(c_full, o_b), flag[i]] + flag[i + 2 :]

    def flag_container(flag: list):
        """A facet of the polytope with a stored ridge list that contains the last face of the flag.

        Between two faces whose dimensions differ by two there are exactly two faces, so every level
        of a flag above its last face can be exchanged by one rotation.  The flags reached in this way
        are searched breadth first (all of them when the search limit allows it) and the first facet
        with a stored ridge list is returned, carried over from its class representative."""
        todo = [flag]
        seen_flags: set = set()
        seen_facets: set = set()
        ptr = 0
        while ptr < len(todo) and ptr < FLAG_SEARCH_LIMIT:
            fl = todo[ptr]
            ptr += 1
            masks = flag_levels(fl)
            fkey = np.packbits(masks[0]).tobytes()
            if fkey not in seen_facets:
                seen_facets.add(fkey)
                cont = container_of_facet(masks[0].astype(np.int8))
                if cont is not None:
                    if ptr > 2:
                        ENGINE_STATS["container_walk_steps"] += 1  # not the facet behind the ridge itself
                    return cont
            for i in range(len(fl) - 1):
                nf = flag_rotate(fl, masks, i)
                nkey = b"".join(np.packbits(m).tobytes() for m in flag_levels(nf)[:-1])
                if nkey not in seen_flags:
                    seen_flags.add(nkey)
                    todo.append(nf)
        return None

    def write_checkpoint():
        if checkpoint is None:
            return
        classes_ck = []
        for k, (c, b, _, _, _, _) in known.items():
            classes_ck.append(
                {
                    "c": list(c),
                    "b": int(b),
                    "expanded": bool(k in expanded),
                    "proof_info": proof_info.get(k),
                    "sec_int": int(class_sec.get(k, 0)),
                }
            )
        if worker is not None:
            _save_checkpoint(
                worker_ck,
                {
                    "scenario": [X, Y, A, B],
                    "classes": classes_ck,
                    "worker_wall_sec_int": int(round(worker_prior + time.time() - t0)),
                    "engine_counters": {k: int(v) for k, v in sorted((worker_counters + ENGINE_STATS).items())},
                },
            )
            return
        _save_checkpoint(
            checkpoint,
            {
                "scenario": [X, Y, A, B],
                "ns_orbits": ns_orbits,
                "ns_diag": ns_diag,
                "ns_violation_witnesses": ns_witnesses,
                "seed_sources": seed_sources,
                "classes": classes_ck,
                "engine_counters": {k: int(v) for k, v in sorted((earlier_counters + ENGINE_STATS).items())},
                "wall_sec_int": int(round(prior_wall + time.time() - t0)),
            },
        )

    top_slicer_box: list = []

    def top_slicer() -> OuterSlicer:
        if not top_slicer_box:
            tm = get_table_maps(X, Y, A, B)
            P_full = np.array([o["p_num"] for o in ns_orbits], dtype=np.int64)
            dens_full = np.array([o["denom"] for o in ns_orbits], dtype=np.int64)
            rep_tables, rep_dens = tm.tables_of_cg(P_full, dens_full)
            rep_local = dens_full == 1
            vertex_tables, v_dens = tm.tables_of_cg(V, np.ones(N, dtype=np.int64))
            assert int(v_dens.max()) == 1
            all_rows = np.ones(len(A_pos), dtype=bool)

            def edges_of(idx_e: int):
                o = ns_orbits[idx_e]
                pn = tuple(int(x) for x in o["p_num"])
                z_m = (b_pos * int(o["denom"]) - A_pos @ np.array(pn, dtype=np.int64) == 0).astype(np.int8)
                nums, dns = edge_endpoints(eng, A_pos, b_pos, all_rows, pn, int(o["denom"]), z_m, None, int(o["stab"]))
                assert len(nums) == o["edges_certified"], "Edge list of a no-signalling vertex is incomplete"
                return tm.tables_of_cg(nums, dns)

            def edge_source():
                return LazyEdges(edges_of)

            top_slicer_box.append(
                OuterSlicer(
                    eng, tm, [], np.arange(D, dtype=np.int64), rep_tables, rep_dens, rep_local, edge_source,
                    vertex_tables, None, None,
                )
            )
        return top_slicer_box[0]

    marks = sorted(progress_marks)
    mark_ptr = 0
    aborted_reason = None
    deferred: list = []
    pending_keys: list = []
    if finalize_partial:
        # Write the record of what is proved so far: classes that were never expanded stay pending
        # (classes that are only being expanded again for their ridge counts are still processed).
        pending_keys = [k for k in queue if k not in expanded and k not in refresh_set]
        queue[:] = [k for k in queue if k in refresh_set]
    if merge_only:
        write_checkpoint()
        pend = sorted(known[k][2] for k in queue)
        print(f"[{tag}] Merged checkpoint written: {len(known)} classes, {len(queue)} pending with |V| in {pend}", flush=True)
        return {
            "scenario": [X, Y, A, B],
            "complete": False,
            "merged_only": True,
            "classes_known": len(known),
            "classes_pending": len(queue),
            "pending_vertex_counts": pend,
            "wall_sec_int": int(round(prior_wall + time.time() - t0)),
        }
    while queue:
        now = time.time()
        while mark_ptr < len(marks) and (now - t0) >= marks[mark_ptr]:
            facets_now = sum(v[4] for v in known.values())
            print(
                f"[{tag}] MARK t>={marks[mark_ptr]:.0f}s: expanded={len(proof_info)}, "
                f"classes={len(known)}, queue={len(queue)}, facets_so_far={facets_now:,}",
                flush=True,
            )
            mark_ptr += 1
        if deadline is not None and now > deadline:
            aborted_reason = f"time_limit_exceeded ({now - t0:.1f}s)"
            break
        if max_classes is not None and len(known) > max_classes:
            aborted_reason = f"max_classes_exceeded ({len(known)} > {max_classes})"
            break

        queue.sort(key=lambda k: known[k][2], reverse=(order == "desc"))
        key = queue.pop(0)
        if key in expanded:
            continue
        c, b, nsat, stab, orb, inc = known[key]
        if (nsat, stab) in leave_unexpanded and worker is None:
            pending_keys.append(key)  # stays in the record as a listed class that is not expanded
            continue
        sat_idx = np.flatnonzero(inc)
        j_drop = next((j for j in range(D) if abs(c[j]) == 1), None)
        if j_drop is None:
            j_drop = next(j for j in range(D) if c[j] != 0)
        cols = [col for col in range(D) if col != j_drop]
        V_sub = V[sat_idx][:, cols]
        tc0 = time.time()

        did_direct = False
        tried_direct = False
        if force_bypass:
            tried_direct = True  # the face is expanded by the bypass without any direct attempt
        elif nsat <= direct_threshold or stab < 8 or direct_dd_time is not None:
            tried_direct = True
            t_lim = 15.0 if stab >= 8 else 120.0
            cap = 180000 if stab >= 8 else 350000
            if direct_dd_time is not None:
                t_lim = float(direct_dd_time)
            if direct_dd_cap is not None:
                cap = int(direct_dd_cap)
            if deadline is not None:
                t_lim = min(t_lim, max(1.0, deadline - time.time()))
            st, rcs, rbs, _, peak = dd_facets_escalating(eng, V_sub, cap, t_lim)
            if st != 0:
                print(
                    f"  [{tag} direct DD not finished] |V|={nsat}, |G_f|={stab}, status={st}, peak_rays={peak}, "
                    f"dt={time.time() - tc0:.1f}s",
                    flush=True,
                )
            if st == 0:
                did_direct = True
                adj_counts: Counter = Counter()
                for r_c_sub, r_b in zip(rcs, rbs):
                    nc, nb, ninc = rotate_ridge_exact(V, V_list, c, b, inc, r_c_sub, r_b, j_drop)
                    _, nkey = add(nc, nb, ninc)
                    adj_counts[nkey] += 1
                proof_info[key] = {
                    "method": "direct_dd_d1",
                    "n_ridges": int(len(rcs)),
                    "peak_rays": int(peak),
                    "n_adj_classes": int(len(adj_counts)),
                    "adjacent": {class_key_id(k): int(v) for k, v in sorted(adj_counts.items())},
                }
                if use_containers:
                    record_ridges(key, inc, sat_idx, cols, rcs, rbs)

        if not did_direct and dd_only:
            deferred.append(key)
            continue

        if not did_direct:
            A_pos_F, b_pos_F = substitute_hyperplane_exact(A_pos, b_pos, c, b, j_drop)
            H_glob_v, H_glob_pos = eng.build_stabilizer(inc, X, Y, A, B, stab)
            H_f_v = restrict_inv_perms_u16(H_glob_v, sat_idx)
            face_ctx = None
            if SLICING["enabled"]:

                def face_provider(
                    c=c, b=b, inc=inc, j_drop=j_drop, V_sub=V_sub, A_pos_F=A_pos_F, H_glob_pos=H_glob_pos, orb=orb
                ):
                    return top_slicer().child_vertices(c, b, inc, j_drop, V_sub, A_pos_F, H_glob_pos, expected_images=orb)

                face_ctx = {
                    "tm": get_table_maps(X, Y, A, B),
                    "chain": [(tuple(int(x) for x in c), int(b), int(j_drop))],
                    "keep": np.array(cols, dtype=np.int64),
                    "provider": face_provider,
                    "global_idx": sat_idx.astype(np.int64),
                    "VT": VT_glob,
                    "flag": [tm_top.slack_weights(c, b)],
                    "flag_search": flag_container if use_containers else None,
                    "shared_cache": shared_cache,
                    "progress_path": (
                        checkpoint.with_name(f"{checkpoint.stem}_progress_{class_key_id(key)}.npz")
                        if checkpoint is not None
                        else None
                    ),
                }
            n_cont0 = ENGINE_STATS["container_faces"]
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
                    balinski=balinski,
                    force_cone_fallback=force_cone_fallback,
                    cross_check=cross_check,
                    slice_ctx=face_ctx,
                )
            except (TimeoutError, RuntimeError) as exc:
                aborted_reason = (
                    f"{exc} [class |V|={nsat}, |G_f|={stab}, orbit={orb}, in-class {time.time() - tc0:.1f}s]"
                )
                queue.insert(0, key)
                break
            adj_counts = Counter()
            for r_c_sub, r_b, _, r_stab in ridge_orbits:
                nc, nb, ninc = rotate_ridge_exact(V, V_list, c, b, inc, r_c_sub, r_b, j_drop)
                _, nkey = add(nc, nb, ninc)
                assert stab % int(r_stab) == 0
                adj_counts[nkey] += stab // int(r_stab)  # size of the orbit of this ridge under the class group
            stats["n_adj_classes"] = int(len(adj_counts))
            stats["n_ridges"] = int(sum(adj_counts.values()))
            stats["adjacent"] = {class_key_id(k): int(v) for k, v in sorted(adj_counts.items())}
            if use_containers:
                stats["faces_by_container"] = int(ENGINE_STATS["container_faces"] - n_cont0)
                VT_F = VT_glob[sat_idx]
                star = orient_group_tables(VT_F, H_glob_pos, H_f_v)
                chain1 = [(tuple(int(x) for x in c), int(b), int(j_drop))]
                keep1 = np.array(cols, dtype=np.int64)
                rc_all: list = []
                rb_all: list = []
                for r_c_sub, r_b, r_inc, _ in ridge_orbits:
                    for i_rc, i_rb, _ in images_under_group(tm_top, chain1, keep1, VT_F, star, H_f_v, r_c_sub, r_b, r_inc):
                        rc_all.append(i_rc)
                        rb_all.append(i_rb)
                assert len(rc_all) == stats["n_ridges"]
                record_ridges(key, inc, sat_idx, cols, rc_all, rb_all)
            proof_info[key] = stats

        expanded.add(key)
        class_sec[key] = int(round(time.time() - tc0)) + int(proof_info[key].get("sec_before_restart_int", 0))
        print(
            f"  [{tag} OK #{len(proof_info):3d}] |V|={nsat:3d}, |G_f|={stab:7d}, orb={orb:10,d}, "
            f"method={proof_info[key]['method']}, dt={time.time() - tc0:.1f}s, classes={len(known)}, "
            f"q={len(queue)}, t={time.time() - t0:.1f}s",
            flush=True,
        )
        write_checkpoint()
        if checkpoint is not None:
            checkpoint.with_name(f"{checkpoint.stem}_progress_{class_key_id(key)}.npz").unlink(missing_ok=True)

    engine_counters = {k: int(v) for k, v in sorted((earlier_counters + ENGINE_STATS).items())}
    if deferred and aborted_reason is None:
        aborted_reason = (
            f"direct double description not finished for {len(deferred)} classes with |V| in "
            f"{sorted(known[k][2] for k in deferred)}"
        )
        queue.extend(deferred)
    if worker is not None and aborted_reason is None:
        write_checkpoint()
        n_new = sum(
            1
            for k in known
            if k not in expanded and assignment.get(k) is None and (known[k][2], known[k][3]) not in leave_unexpanded
        )
        print(
            f"[{tag}] Worker {worker[0]}/{worker[1]} finished in {time.time() - t0:.1f}s: "
            f"classes_known={len(known)}, discovered_unassigned={n_new}",
            flush=True,
        )
        return {
            "scenario": [X, Y, A, B],
            "complete": False,
            "worker": [int(worker[0]), int(worker[1])],
            "worker_done": True,
            "classes_known": len(known),
            "classes_discovered_unassigned": int(n_new),
            "engine_counters": engine_counters,
            "worker_wall_sec_int": int(round(worker_prior + time.time() - t0)),
        }
    if aborted_reason is not None:
        write_checkpoint()
        total_facets_so_far = sum(v[4] for v in known.values())
        print(
            f"[{tag}] STOPPED ({aborted_reason}): "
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
            "bypass_stack_at_stop": getattr(expand_face_ns_bypass, "_failure_stack", None) or [],
            "class_methods_so_far": dict(sorted(Counter(v["method"] for v in proof_info.values()).items())),
            "engine_counters": engine_counters,
            "wall_sec_int": int(round(prior_wall + time.time() - t0)),
        }

    # 3. Exact verification and exact quantum violation of every class
    rows = sorted(known.items(), key=lambda kv: (-kv[1][2], -kv[1][3], kv[0]))
    total_facets = sum(v[4] for v in known.values())
    id_of_key_id = {class_key_id(k): idx for idx, (k, _) in enumerate(rows, 1)}
    assert len(id_of_key_id) == len(rows)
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
                "expand_sec_int": int(class_sec.get(k, 0)),
                "expanded": bool(k in proof_info),
                "proof_info": {
                    kk: vv
                    for kk, vv in proof_info.get(
                        k, {"method": "depth0_ns_bypass"} if k == pos_key else {"method": "not_expanded"}
                    ).items()
                    if kk != "adjacent"
                },
                "ridges_to_class": (
                    {str(id_of_key_id[kid]): int(cnt) for kid, cnt in proof_info[k]["adjacent"].items()}
                    if k in proof_info and "adjacent" in proof_info[k]
                    else None
                ),
                "quantum_violation": q_cert,
            }
        )
    # Each ridge between two classes is counted from both sides: |O_i| n_ij == |O_j| n_ji.
    by_id = {cls["id"]: cls for cls in classes_out}
    mismatches = []
    for cls in classes_out:
        if cls["ridges_to_class"] is None:
            continue
        assert sum(cls["ridges_to_class"].values()) == cls["proof_info"]["n_ridges"]
        for jd, n_ij in cls["ridges_to_class"].items():
            other = by_id[int(jd)]
            if other["ridges_to_class"] is None:
                if (cls["orbit"] * n_ij) % other["orbit"] != 0:
                    mismatches.append([cls["id"], int(jd), cls["orbit"], n_ij, other["orbit"], -1])
                continue
            n_ji = other["ridges_to_class"].get(str(cls["id"]), 0)
            if cls["orbit"] * n_ij != other["orbit"] * n_ji:
                mismatches.append([cls["id"], int(jd), cls["orbit"], n_ij, other["orbit"], n_ji])
    if mismatches:
        print(f"[{tag}] RIDGE DOUBLE COUNTING FAILS for {len(mismatches)} pairs, e.g. {mismatches[:6]}", flush=True)
        return {
            "scenario": [X, Y, A, B],
            "complete": False,
            "aborted_reason": "ridge double counting between classes fails",
            "ridge_double_counting_mismatches": mismatches,
            "classes_unverified": classes_out,
            "wall_sec_int": int(round(prior_wall + time.time() - t0)),
        }

    # Classes that are not expanded yet: by double counting, the number of ridges of the
    # representative shared with each expanded class is already known exactly.
    pending_ids = sorted(cls["id"] for cls in classes_out if cls["proof_info"]["method"] == "not_expanded")
    assert len(pending_ids) == len(pending_keys)
    for pid in pending_ids:
        pend = by_id[pid]
        implied = {}
        for cls in classes_out:
            if cls["ridges_to_class"] and str(pid) in cls["ridges_to_class"]:
                num = cls["orbit"] * cls["ridges_to_class"][str(pid)]
                assert num % pend["orbit"] == 0
                implied[str(cls["id"])] = num // pend["orbit"]
        pend["ridges_shared_with_expanded_classes"] = implied

    elapsed_int = int(round(prior_wall + time.time() - t0))
    is_complete = not pending_ids
    print(
        f"*** {'COMPLETE' if is_complete else 'PARTIAL'} {tag} in {prior_wall + time.time() - t0:.2f}s: "
        f"{len(classes_out)} classes, {total_facets:,} facets, not expanded: {len(pending_ids)}, "
        f"OQP26B violated={n_violated}/{len(classes_out) - 1} (unviolated={n_unviolated}) ***",
        flush=True,
    )
    return {
        "scenario": [X, Y, A, B],
        "dimension_D": D,
        "n_vertices": N,
        "group_order": g_ord,
        "complete": is_complete,
        "classes_not_expanded": pending_ids,
        "n_classes": len(classes_out),
        "total_facets": total_facets,
        "ns_total_vertices": tot_ns_verts,
        "ns_orbits": ns_orbits,
        "ns_violation_witnesses": ns_witnesses,
        "seed_sources": seed_sources,
        "oqp26b_all_violated": (not skip_quantum and n_unviolated == 0),
        "engine_counters": engine_counters,
        "wall_sec_int": elapsed_int,
        "classes": classes_out,
    }


def certificate_fingerprint(rec: dict) -> dict:
    """The fields of a certificate that do not depend on the run (machine, limits, representatives)."""
    out = {
        "scenario": rec["scenario"],
        "ns_total_vertices": rec.get("ns_total_vertices"),
        "ns_orbits": [
            [o["denom"], o["active_pos"], o["stab"], o["orbit"], o["edges_certified"], o["edges_to_orbit"]]
            for o in rec.get("ns_orbits", [])
        ],
    }
    if "classes" in rec:
        out["n_classes"] = rec["n_classes"]
        out["total_facets"] = rec["total_facets"]
        out["classes"] = sorted([c["n_sat"], c["stab"], c["orbit"], c["effective_outcomes"]] for c in rec["classes"])
        out["not_expanded"] = sorted(
            [c["n_sat"], c["stab"], c["orbit"]] for c in rec["classes"] if c["proof_info"]["method"] == "not_expanded"
        )
        # Ridges of each expanded representative by neighbouring class: an invariant of the class,
        # whichever method expanded it.
        out["ridge_counts"] = sorted(
            [c["id"], sorted([int(j), int(n)] for j, n in c["ridges_to_class"].items())]
            for c in rec["classes"]
            if c.get("ridges_to_class")
        )
    return out


SCENARIO_MAP = {
    "2233": (2, 2, 3, 3, "baseline_2233.json"),
    "2342": (2, 3, 4, 2, "baseline_2342.json"),
    "3332": (3, 3, 3, 2, "baseline_3332.json"),
    "3342": (3, 3, 4, 2, "complete_3342.json"),
    "2245": (2, 2, 4, 5, "complete_2245.json"),
}


def main():
    parser = argparse.ArgumentParser(
        description="Exact completeness prover with the Balinski stop rule and the face-level cone fallback."
    )
    parser.add_argument(
        "--scenarios",
        default="2233,2342,3332",
        help="Comma-separated scenarios from {2233,2342,3332,3342,2245}",
    )
    parser.add_argument("--time-limit", type=float, default=None, help="Optional per-scenario time limit in seconds")
    parser.add_argument("--max-classes", type=int, default=None, help="Optional cap on discovered classes")
    parser.add_argument("--ns-only", action="store_true", help="Only enumerate the no-signalling vertices")
    parser.add_argument("--skip-quantum", action="store_true", help="Skip the quantum violation search")
    parser.add_argument("--direct-threshold", type=int, default=100, help="Vertex count up to which DD is tried first")
    parser.add_argument("--no-balinski", action="store_true", help="Disable the Balinski stop rule (for comparison)")
    parser.add_argument("--order", choices=["asc", "desc"], default="asc", help="Class expansion order by incidence")
    parser.add_argument("--checkpoint-dir", type=Path, default=None, help="Directory for resumable checkpoints")
    parser.add_argument("--marks", default="", help="Comma-separated progress marks in seconds")
    parser.add_argument("--out-dir", type=Path, default=DATA_DIR, help="Output directory for certificates")
    parser.add_argument("--out-name", default="", help="File name of the output (single scenario only)")
    parser.add_argument(
        "--compare-with",
        type=Path,
        default=None,
        help="Directory of certificates; the run-independent fields of each output must equal those of the "
        "file of the same name there",
    )
    parser.add_argument("--trace-depth", type=int, default=1, help="Print bypass progress up to this recursion depth")
    parser.add_argument("--direct-dd-time", type=float, default=None, help="Time limit of the direct DD of every class")
    parser.add_argument("--direct-dd-cap", type=int, default=None, help="Ray cap of the direct DD of every class")
    parser.add_argument("--dd-only", action="store_true", help="Leave a class unexpanded when its direct DD fails")
    parser.add_argument("--no-face-cache", action="store_true", help="Do not reuse facet lists of repeated sub-faces")
    parser.add_argument(
        "--chain-stabilisers",
        action="store_true",
        help="Expand ridges modulo the stabiliser inside the parent group only (not the full stabiliser)",
    )
    parser.add_argument("--cache-min-vertices", type=int, default=100, help="Smallest sub-face that is stored for reuse")
    parser.add_argument(
        "--cache-dd-min-sec", type=float, default=0.5, help="A double-description result is stored if it took this long"
    )
    parser.add_argument(
        "--force-bypass-depth",
        type=int,
        default=0,
        help="Expand faces up to this recursion depth by the bypass without a direct attempt (testing only)",
    )
    parser.add_argument(
        "--slice",
        action="store_true",
        help="Derive the outer vertices of a face by slicing the outer polytope of its parent",
    )
    parser.add_argument(
        "--containers",
        action="store_true",
        help="Read the facets of a face off the complete ridge list of an expanded facet that contains it",
    )
    parser.add_argument(
        "--sub-dd-skip", type=int, default=None, help="No direct DD at depth >= 3 for faces with at least this many vertices"
    )
    parser.add_argument(
        "--d2-dd-skip", type=int, default=None, help="No direct DD at depth 2 for ridges with at least this many vertices"
    )
    parser.add_argument("--sub-dd-time", type=float, default=None, help="Minimum time limit of the direct DD of ridges")
    parser.add_argument("--d2-dd-time", type=float, default=None, help="Minimum time limit of the direct DD at depth 2")
    parser.add_argument("--sub-dd-cap", type=int, default=None, help="Minimum ray cap of the direct DD of ridges")
    parser.add_argument(
        "--assign", default="", help="Worker id of every pending class of the shared checkpoint, in its fixed order"
    )
    parser.add_argument("--worker", default="", help="k/n: expand only the classes assigned to worker k of n")
    parser.add_argument("--merge-workers", type=int, default=0, help="Load the n worker checkpoints, then continue")
    parser.add_argument("--merge-only", action="store_true", help="Write the merged checkpoint and stop")
    parser.add_argument(
        "--leave-unexpanded",
        default="",
        help="Classes that are listed but not expanded, as comma-separated `vertices:stabiliser` pairs",
    )
    parser.add_argument(
        "--finalize-partial",
        action="store_true",
        help="Verify the classes of the checkpoint and write the record without expanding the pending ones",
    )
    parser.add_argument(
        "--refresh-adjacency",
        action="store_true",
        help="Expand again the classes of the checkpoint that carry no ridge counts",
    )
    parser.add_argument(
        "--seed-certificates",
        default="",
        help="Comma-separated certificates of smaller scenarios whose lifted classes are added as seeds",
    )
    parser.add_argument(
        "--random-seeds",
        type=int,
        default=0,
        help="Number of random linear objectives used to propose extra (exactly certified) seed facets",
    )
    parser.add_argument(
        "--force-cone-fallback",
        action="store_true",
        help="Use the cone fallback for every face tangent cone (testing only)",
    )
    parser.add_argument(
        "--force-bypass",
        action="store_true",
        help="Expand every class by the no-signalling bypass, without a direct attempt (testing only)",
    )
    parser.add_argument(
        "--cross-check",
        action="store_true",
        help="Recompute every finished tangent-cone double description by polarity and compare (testing only)",
    )
    args = parser.parse_args()
    out_dir = args.out_dir if args.out_dir.is_absolute() else (Path.cwd() / args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    marks = tuple(float(x) for x in args.marks.split(",") if x.strip())
    global TRACE_DEPTH
    TRACE_DEPTH = int(args.trace_depth)
    DD_POLICY["sub_time"] = args.sub_dd_time
    DD_POLICY["sub_cap"] = args.sub_dd_cap
    DD_POLICY["sub_skip_vertices"] = args.sub_dd_skip
    DD_POLICY["d2_time"] = args.d2_dd_time
    DD_POLICY["d2_skip_vertices"] = args.d2_dd_skip
    SLICING["enabled"] = bool(args.slice)
    SLICING["containers"] = bool(args.containers)
    SLICING["cache"] = not args.no_face_cache
    SLICING["full_stabilisers"] = not args.chain_stabilisers
    SLICING["cache_min_vertices"] = int(args.cache_min_vertices)
    SLICING["cache_dd_min_sec"] = float(args.cache_dd_min_sec)
    DD_POLICY["force_bypass_depth"] = int(args.force_bypass_depth)

    with tempfile.TemporaryDirectory(prefix="oqp1_3342_") as tmp:
        dd_lib, sym_lib = compile_c_libs(Path(tmp))
        eng = ExactEngineGeneral(dd_lib, sym_lib)
        for tok in args.scenarios.split(","):
            tok = tok.strip()
            if not tok:
                continue
            X, Y, A, B, fname = SCENARIO_MAP[tok]
            ck = None
            if args.checkpoint_dir is not None:
                args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
                ck = args.checkpoint_dir / f"checkpoint_{tok}.json"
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
                balinski=not args.no_balinski,
                order=args.order,
                checkpoint=ck,
                progress_marks=marks,
                force_cone_fallback=args.force_cone_fallback,
                force_bypass=args.force_bypass,
                cross_check=args.cross_check,
                random_seeds=args.random_seeds,
                seed_certificates=tuple(
                    (Path(x) if Path(x).is_absolute() else ROOT / x) for x in args.seed_certificates.split(",") if x.strip()
                ),
                worker=(tuple(int(x) for x in args.worker.split("/")) if args.worker else None),
                merge_workers=args.merge_workers,
                direct_dd_time=args.direct_dd_time,
                direct_dd_cap=args.direct_dd_cap,
                dd_only=args.dd_only,
                assign=(tuple(int(x) for x in args.assign.split(",")) if args.assign else None),
                merge_only=args.merge_only,
                refresh_adjacency=args.refresh_adjacency,
                finalize_partial=args.finalize_partial,
                leave_unexpanded=tuple(
                    (int(t.split(":")[0]), int(t.split(":")[1])) for t in args.leave_unexpanded.split(",") if t.strip()
                ),
            )
            if args.out_name:
                assert len([t for t in args.scenarios.split(",") if t.strip()]) == 1, "--out-name needs one scenario"
                out_path = out_dir / args.out_name
            elif res.get("complete"):
                out_path = out_dir / fname
            elif "classes_not_expanded" in res:
                out_path = out_dir / f"partial_{tok}.json"
            elif res.get("merged_only"):
                out_path = out_dir / f"merged_{tok}.json"
            elif res.get("worker_done"):
                out_path = out_dir / f"worker_{tok}_{res['worker'][0]}of{res['worker'][1]}.json"
            elif res.get("ns_complete"):
                out_path = out_dir / f"ns_{tok}.json"
            else:
                out_path = out_dir / f"diag_{tok}.json"
            out_path.write_text(json.dumps(res, indent=2) + "\n")
            print(f"Wrote {out_path.name}", flush=True)
            if args.compare_with is not None:
                ref_dir = args.compare_with if args.compare_with.is_absolute() else (Path.cwd() / args.compare_with)
                ref = json.loads((ref_dir / out_path.name).read_text())
                assert certificate_fingerprint(res) == certificate_fingerprint(ref), (
                    f"{out_path.name} differs from the reference in its run-independent fields"
                )
                print(f"{out_path.name}: run-independent fields equal those of the reference", flush=True)


if __name__ == "__main__":
    main()
